"""
agents.py — EZCook Multi-Agent Pipeline (LangChain Orchestration)

Three specialized agents as described in the EZCook architecture:
  - Module 1: IngredientAnalyzerAgent   — parse, normalize, categorize ingredients
  - Module 2: RecipeGenerationAgent     — RAG-grounded LLM recipe generation
  - Module 3: NutritionChefTipAgent     — calorie, macro, dietary enrichment + chef tips

Each agent uses Groq's LLaMA 3 via LangChain's ChatGroq interface.
The agents run sequentially: Module1 → Module2 → Module3
"""

import json
import os
import re
from langchain_groq import ChatGroq
from langchain.schema import SystemMessage, HumanMessage
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
LLM_MODEL = "llama-3.3-70b-versatile"
TEMPERATURE = 0.6
MAX_TOKENS = 3000


def _get_llm(streaming: bool = False) -> ChatGroq:
    """Initialise ChatGroq LLM instance."""
    callbacks = [StreamingStdOutCallbackHandler()] if streaming else []
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=LLM_MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        callbacks=callbacks
    )


def _parse_json_response(raw: str) -> dict | list:
    """Safely parse JSON from LLM output, stripping markdown fences."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return json.loads(cleaned)


# ══════════════════════════════════════════════════════════════
# MODULE 1 — INGREDIENT ANALYZER AGENT
# ══════════════════════════════════════════════════════════════

class IngredientAnalyzerAgent:
    """
    Module 1: Processes raw user ingredient input into a structured
    ingredient profile for downstream agents.

    Output schema:
    {
      "normalized_ingredients": [...],
      "dish_categories": [...],
      "cuisine_affinity": "...",
      "dietary_flags": [...],
      "missing_key_ingredients": [...],
      "user_filters": { "cuisine": "...", "difficulty": "...", "meal_type": "..." }
    }
    """

    SYSTEM_PROMPT = """You are the Ingredient Analyzer Agent for EZCook — an AI culinary assistant.

Your job is to analyze a user's ingredient list and produce a structured ingredient profile.

You MUST respond with ONLY a valid JSON object. No explanations, no markdown, no extra text.

The JSON must follow this exact schema:
{
  "normalized_ingredients": ["list of cleaned ingredient names"],
  "dish_categories": ["e.g. Curry", "Stir Fry", "Pasta", "Soup", "Salad"],
  "cuisine_affinity": "most likely cuisine based on ingredients, or the user's selected cuisine",
  "dietary_flags": ["Vegetarian", "Vegan", "Gluten-Free", "Low-Carb", "Dairy-Free"],
  "missing_key_ingredients": ["ingredients that would significantly improve recipes but are absent"],
  "user_filters": {
    "cuisine": "...",
    "difficulty": "...",
    "meal_type": "..."
  }
}

Rules:
- Normalize ingredient names (e.g. "tomatos" → "tomatoes", "chiken" → "chicken")
- Identify 2-4 dish categories that suit the ingredient combination
- Detect dietary flags only if the ingredient list truly supports them
- Suggest 1-3 missing key ingredients that would unlock better recipes
"""

    def __init__(self):
        self.llm = _get_llm()
        print("[Module 1] Ingredient Analyzer Agent initialised.")

    def analyze(self, ingredients: list[str], filters: dict) -> dict:
        """
        Analyze ingredients and return a structured profile.

        Args:
            ingredients: raw list of user-provided ingredient strings
            filters: dict with keys cuisine, difficulty, meal_type

        Returns:
            Structured ingredient profile dict
        """
        print(f"[Module 1] Analyzing {len(ingredients)} ingredients: {ingredients}")

        user_message = f"""User's ingredients: {', '.join(ingredients)}

User's selected filters:
- Cuisine: {filters.get('cuisine', 'any')}
- Difficulty: {filters.get('difficulty', 'any')}
- Meal Type: {filters.get('meal_type', 'any')}

Analyze these ingredients and return the structured JSON profile."""

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_message)
        ]

        response = self.llm.invoke(messages)
        raw = response.content

        profile = _parse_json_response(raw)
        # Always carry forward the user filters
        profile["user_filters"] = filters
        print(f"[Module 1] Profile generated: {json.dumps(profile, indent=2)}")
        return profile


# ══════════════════════════════════════════════════════════════
# MODULE 2 — RAG RECIPE GENERATION AGENT
# ══════════════════════════════════════════════════════════════

class RecipeGenerationAgent:
    """
    Module 2: Takes the structured ingredient profile + RAG-retrieved
    culinary context and generates exactly 3 personalized recipes.

    Output: List of 3 recipe dicts (without nutrition enrichment yet)
    """

    SYSTEM_PROMPT = """You are the Recipe Generation Agent for EZCook — an AI culinary assistant.

You receive:
1. A structured ingredient profile (from the Ingredient Analyzer Agent)
2. Relevant recipe context retrieved from a curated culinary knowledge base via RAG

Your job is to generate EXACTLY 3 personalized, step-by-step recipes.

You MUST respond with ONLY a valid JSON array of exactly 3 recipe objects. No explanations, no markdown.

Each recipe object must follow this schema:
{
  "name": "Recipe Name",
  "emoji": "one relevant food emoji",
  "description": "One appetizing sentence describing the dish",
  "time": "e.g. 25 mins",
  "difficulty": "Easy / Medium / Hard",
  "dish_category": "e.g. Curry / Pasta / Stir Fry",
  "cuisine": "e.g. Indian / Italian / Chinese",
  "ingredients_used": ["user ingredients used in this recipe"],
  "extra_ingredients": ["additional ingredients needed beyond the user's list"],
  "steps": ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"]
}

Rules:
- Use the RAG context as culinary grounding — do not hallucinate unrealistic recipes
- Make the 3 recipes varied (different cuisines, techniques, or dish types if possible)
- Prefer recipes that use the majority of the user's provided ingredients
- Respect the user's filters (cuisine, difficulty, meal type)
- Steps should be clear, numbered, and practical for a home cook
"""

    def __init__(self):
        self.llm = _get_llm()
        print("[Module 2] Recipe Generation Agent initialised.")

    def generate(self, ingredient_profile: dict, rag_context: str) -> list[dict]:
        """
        Generate 3 recipes grounded in RAG context.

        Args:
            ingredient_profile: output from Module 1
            rag_context: formatted string of retrieved recipe contexts from ChromaDB

        Returns:
            List of 3 recipe dicts
        """
        filters = ingredient_profile.get("user_filters", {})
        print(f"[Module 2] Generating recipes with RAG context...")

        user_message = f"""INGREDIENT PROFILE (from Ingredient Analyzer):
{json.dumps(ingredient_profile, indent=2)}

RAG KNOWLEDGE BASE CONTEXT:
{rag_context}

USER FILTERS:
- Cuisine preference: {filters.get('cuisine', 'any')}
- Difficulty: {filters.get('difficulty', 'any')}
- Meal type: {filters.get('meal_type', 'any')}

Generate exactly 3 personalized, step-by-step recipes using the above context."""

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_message)
        ]

        response = self.llm.invoke(messages)
        raw = response.content

        recipes = _parse_json_response(raw)
        print(f"[Module 2] Generated {len(recipes)} recipes.")
        return recipes


# ══════════════════════════════════════════════════════════════
# MODULE 3 — NUTRITION & CHEF TIP AGENT
# ══════════════════════════════════════════════════════════════

class NutritionChefTipAgent:
    """
    Module 3: Enriches each generated recipe with:
    - Calorie estimate and macro breakdown (protein, carbs, fat)
    - Dietary compatibility flags
    - One professional chef tip
    - One ingredient substitution suggestion
    """

    SYSTEM_PROMPT = """You are the Nutrition & Chef Tip Agent for EZCook — an AI culinary assistant.

You receive a list of generated recipes. For each recipe, you must enrich it with:
1. Estimated calorie count per serving
2. Macro breakdown: protein, carbs, fat
3. Dietary compatibility flags
4. One professional chef tip to improve technique, flavour, or presentation
5. One ingredient substitution suggestion

You MUST respond with ONLY a valid JSON array. Same number of recipes as input. No extra text.

Each enriched recipe must contain ALL original fields PLUS:
{
  "calories": "e.g. ~380 kcal",
  "protein": "e.g. ~18g",
  "carbs": "e.g. ~32g",
  "fat": "e.g. ~14g",
  "dietary_flags": ["Vegetarian", "Gluten-Free", etc.],
  "tip": "One professional chef tip",
  "substitution": "One ingredient substitution suggestion"
}

Rules:
- Nutrition values should be realistic estimates based on standard ingredient quantities
- Dietary flags must be accurate based on the actual ingredient list
- Chef tips should be professional, specific, and genuinely useful (not generic)
- Substitutions should be practical and improve accessibility of the recipe
"""

    def __init__(self):
        self.llm = _get_llm()
        print("[Module 3] Nutrition & Chef Tip Agent initialised.")

    def enrich(self, recipes: list[dict]) -> list[dict]:
        """
        Enrich each recipe with nutrition data, dietary flags, chef tip, substitution.

        Args:
            recipes: list of recipe dicts from Module 2

        Returns:
            List of fully enriched recipe dicts
        """
        print(f"[Module 3] Enriching {len(recipes)} recipes with nutrition and chef tips...")

        user_message = f"""Here are the generated recipes to enrich:

{json.dumps(recipes, indent=2)}

For each recipe, add: calories, protein, carbs, fat, dietary_flags, tip, and substitution.
Return the complete enriched recipe array."""

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_message)
        ]

        response = self.llm.invoke(messages)
        raw = response.content

        enriched = _parse_json_response(raw)
        print(f"[Module 3] Enrichment complete for {len(enriched)} recipes.")
        return enriched


# ══════════════════════════════════════════════════════════════
# ORCHESTRATOR — Runs all 3 agents in sequence
# ══════════════════════════════════════════════════════════════

class EZCookOrchestrator:
    """
    LangChain-style multi-agent orchestrator for EZCook.
    Manages the sequential execution of:
      Module 1 → Module 2 (with RAG) → Module 3
    """

    def __init__(self, rag_engine):
        self.ingredient_analyzer = IngredientAnalyzerAgent()
        self.recipe_generator = RecipeGenerationAgent()
        self.nutrition_agent = NutritionChefTipAgent()
        self.rag_engine = rag_engine
        print("[Orchestrator] EZCook multi-agent pipeline ready.")

    def run(self, ingredients: list[str], filters: dict) -> dict:
        """
        Execute the full 3-module pipeline.

        Args:
            ingredients: raw ingredient list from user
            filters: dict with cuisine, difficulty, meal_type

        Returns:
            Final result dict with recipes and pipeline metadata
        """
        print("\n" + "="*60)
        print("  EZCook Multi-Agent Pipeline Starting")
        print("="*60)

        # ── Module 1: Ingredient Analysis ──────────────────
        print("\n[Pipeline] Running Module 1 — Ingredient Analyzer...")
        ingredient_profile = self.ingredient_analyzer.analyze(ingredients, filters)

        # ── RAG Retrieval ───────────────────────────────────
        print("\n[Pipeline] Running RAG Retrieval (ChromaDB)...")
        rag_contexts = self.rag_engine.retrieve(ingredient_profile)
        rag_context_str = self.rag_engine.format_contexts_for_prompt(rag_contexts)

        # ── Module 2: Recipe Generation ─────────────────────
        print("\n[Pipeline] Running Module 2 — Recipe Generation Agent...")
        raw_recipes = self.recipe_generator.generate(ingredient_profile, rag_context_str)

        # ── Module 3: Nutrition Enrichment ──────────────────
        print("\n[Pipeline] Running Module 3 — Nutrition & Chef Tip Agent...")
        enriched_recipes = self.nutrition_agent.enrich(raw_recipes)

        print("\n" + "="*60)
        print("  EZCook Pipeline Complete")
        print("="*60 + "\n")

        return {
            "recipes": enriched_recipes,
            "ingredient_profile": ingredient_profile,
            "rag_contexts_used": len(rag_contexts),
            "pipeline_modules_run": ["Module1_IngredientAnalyzer", "RAG_ChromaDB", "Module2_RecipeGeneration", "Module3_NutritionAgent"]
        }
