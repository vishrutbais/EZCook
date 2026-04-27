"""
rag_engine.py — EZCook RAG Pipeline (Module 2 support)

Responsibilities:
  - Load the curated recipe knowledge base from recipe_data.json
  - Generate sentence embeddings using SentenceTransformers
  - Store and index recipe embeddings in ChromaDB
  - Perform top-K semantic similarity search given an ingredient query
"""

import json
import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ── Constants ──────────────────────────────────────────────
RECIPE_DATA_PATH = os.path.join(os.path.dirname(__file__), "recipe_data.json")
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_store")
COLLECTION_NAME = "ezcook_recipes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # lightweight, fast, good quality
TOP_K = 4                               # number of relevant recipes to retrieve


class RAGEngine:
    """
    Manages the ChromaDB vector store and semantic retrieval
    for the EZCook recipe knowledge base.
    """

    def __init__(self):
        print("[RAG] Initialising RAG engine...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        self.collection = self._get_or_create_collection()
        self._ensure_knowledge_base_loaded()
        print("[RAG] RAG engine ready.")

    # ── Collection setup ───────────────────────────────────

    def _get_or_create_collection(self):
        """Get existing ChromaDB collection or create a new one."""
        return self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # cosine similarity for semantic search
        )

    def _ensure_knowledge_base_loaded(self):
        """Load recipe knowledge base into ChromaDB if not already done."""
        existing_count = self.collection.count()
        if existing_count > 0:
            print(f"[RAG] Knowledge base already loaded: {existing_count} recipes in ChromaDB.")
            return

        print("[RAG] Loading recipe knowledge base into ChromaDB...")
        with open(RECIPE_DATA_PATH, "r", encoding="utf-8") as f:
            recipes = json.load(f)

        documents = []
        metadatas = []
        ids = []
        embeddings = []

        for recipe in recipes:
            # Build a rich text document for embedding
            doc_text = self._recipe_to_document(recipe)
            embedding = self.embedder.encode(doc_text).tolist()

            documents.append(doc_text)
            metadatas.append({
                "id": recipe["id"],
                "name": recipe["name"],
                "cuisine": recipe["cuisine"],
                "dish_category": recipe["dish_category"],
                "meal_type": recipe["meal_type"],
                "difficulty": recipe["difficulty"],
                "dietary_flags": ", ".join(recipe.get("dietary_flags", [])),
                "tags": ", ".join(recipe.get("tags", [])),
                "chef_tip": recipe.get("chef_tip", ""),
                "substitution": recipe.get("substitution", ""),
            })
            ids.append(recipe["id"])
            embeddings.append(embedding)

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )
        print(f"[RAG] Loaded {len(recipes)} recipes into ChromaDB.")

    def _recipe_to_document(self, recipe: dict) -> str:
        """
        Convert a recipe dict into a rich text string for embedding.
        Combines name, cuisine, ingredients, steps and tags for
        maximum semantic coverage.
        """
        parts = [
            f"Recipe: {recipe['name']}",
            f"Cuisine: {recipe['cuisine']}",
            f"Category: {recipe['dish_category']}",
            f"Meal Type: {recipe['meal_type']}",
            f"Difficulty: {recipe['difficulty']}",
            f"Dietary: {', '.join(recipe.get('dietary_flags', []))}",
            f"Base Ingredients: {', '.join(recipe.get('base_ingredients', []))}",
            f"Spices: {', '.join(recipe.get('spices', []))}",
            f"Tags: {', '.join(recipe.get('tags', []))}",
            f"Steps: {' '.join(recipe.get('steps', []))}",
        ]
        return " | ".join(parts)

    # ── Retrieval ──────────────────────────────────────────

    def retrieve(self, ingredient_profile: dict, top_k: int = TOP_K) -> list[dict]:
        """
        Perform semantic similarity search against the recipe knowledge base.

        Args:
            ingredient_profile: structured output from Module 1 (Ingredient Analyzer)
            top_k: number of top results to return

        Returns:
            List of relevant recipe context dicts for use in Module 2 prompt
        """
        # Build a semantic query from the ingredient profile
        query_text = self._profile_to_query(ingredient_profile)
        print(f"[RAG] Semantic query: {query_text}")

        # Generate query embedding
        query_embedding = self.embedder.encode(query_text).tolist()

        # Query ChromaDB for top-K similar recipes
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        contexts = []
        if results and results["metadatas"]:
            for i, meta in enumerate(results["metadatas"][0]):
                distance = results["distances"][0][i]
                similarity_score = round(1 - distance, 3)  # convert cosine distance to similarity
                contexts.append({
                    "recipe_name": meta.get("name"),
                    "cuisine": meta.get("cuisine"),
                    "dish_category": meta.get("dish_category"),
                    "dietary_flags": meta.get("dietary_flags"),
                    "chef_tip": meta.get("chef_tip"),
                    "substitution": meta.get("substitution"),
                    "document": results["documents"][0][i],
                    "similarity_score": similarity_score
                })

        print(f"[RAG] Retrieved {len(contexts)} relevant recipe contexts.")
        return contexts

    def _profile_to_query(self, profile: dict) -> str:
        """Convert Module 1 ingredient profile into a semantic search query."""
        parts = []

        ingredients = profile.get("normalized_ingredients", [])
        if ingredients:
            parts.append(f"Ingredients: {', '.join(ingredients)}")

        dish_categories = profile.get("dish_categories", [])
        if dish_categories:
            parts.append(f"Dish categories: {', '.join(dish_categories)}")

        cuisine = profile.get("cuisine_affinity", "")
        if cuisine and cuisine != "any":
            parts.append(f"Cuisine: {cuisine}")

        dietary_flags = profile.get("dietary_flags", [])
        if dietary_flags:
            parts.append(f"Dietary: {', '.join(dietary_flags)}")

        meal_type = profile.get("meal_type", "")
        if meal_type and meal_type != "any":
            parts.append(f"Meal type: {meal_type}")

        return " | ".join(parts) if parts else ", ".join(ingredients)

    def format_contexts_for_prompt(self, contexts: list[dict]) -> str:
        """
        Format retrieved contexts into a readable string for the LLM prompt.
        """
        if not contexts:
            return "No specific reference recipes retrieved."

        lines = ["=== RETRIEVED RECIPE KNOWLEDGE BASE CONTEXT ==="]
        for i, ctx in enumerate(contexts, 1):
            lines.append(f"\n[Context {i}] {ctx['recipe_name']} ({ctx['cuisine']} | {ctx['dish_category']})")
            lines.append(f"  Dietary: {ctx['dietary_flags']}")
            lines.append(f"  Similarity Score: {ctx['similarity_score']}")
            lines.append(f"  Chef Tip Reference: {ctx['chef_tip']}")
            lines.append(f"  Substitution Reference: {ctx['substitution']}")
        lines.append("\n=== END OF CONTEXT ===")
        return "\n".join(lines)
