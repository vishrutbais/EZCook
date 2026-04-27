"""
app.py — EZCook Flask Backend

Main API server that:
  - Serves the frontend (index.html)
  - Exposes POST /api/generate endpoint
  - Initialises the RAG engine and agent orchestrator on startup
  - Accepts ingredient + filter inputs, runs the full pipeline, returns recipes
"""

import os
import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv

from rag_engine import RAGEngine
from agents import EZCookOrchestrator

# ── Load environment variables ──────────────────────────────
load_dotenv()

# ── Flask app setup ─────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# ── Initialise RAG engine and orchestrator on startup ───────
print("[App] Initialising EZCook backend...")
rag_engine = RAGEngine()
orchestrator = EZCookOrchestrator(rag_engine)
print("[App] Backend ready. Listening for requests...")


# ── Routes ──────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the EZCook frontend."""
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate_recipes():
    """
    POST /api/generate

    Request body (JSON):
    {
      "ingredients": ["eggs", "tomato", "onion"],
      "filters": {
        "cuisine": "any",
        "difficulty": "any",
        "meal_type": "any"
      }
    }

    Response (JSON):
    {
      "success": true,
      "recipes": [...],
      "ingredient_profile": {...},
      "rag_contexts_used": 4,
      "pipeline_modules_run": [...]
    }
    """
    try:
        data = request.get_json()

        # ── Input validation ────────────────────────────────
        if not data:
            return jsonify({"success": False, "error": "No JSON body provided."}), 400

        ingredients = data.get("ingredients", [])
        filters = data.get("filters", {})

        if not ingredients or not isinstance(ingredients, list):
            return jsonify({"success": False, "error": "Please provide a non-empty ingredients list."}), 400

        if len(ingredients) > 20:
            return jsonify({"success": False, "error": "Too many ingredients. Please limit to 20."}), 400

        # Clean ingredient inputs
        ingredients = [str(i).strip() for i in ingredients if str(i).strip()]

        # Sanitize filter values
        valid_cuisines = {"any", "Indian", "Italian", "Mexican", "Chinese", "Mediterranean", "American", "Japanese", "French"}
        valid_difficulties = {"any", "Easy", "Medium", "Hard"}
        valid_meal_types = {"any", "Breakfast", "Lunch", "Dinner", "Snack", "Dessert"}

        filters = {
            "cuisine": filters.get("cuisine", "any") if filters.get("cuisine") in valid_cuisines else "any",
            "difficulty": filters.get("difficulty", "any") if filters.get("difficulty") in valid_difficulties else "any",
            "meal_type": filters.get("meal_type", "any") if filters.get("meal_type") in valid_meal_types else "any",
        }

        # ── Run the multi-agent pipeline ────────────────────
        result = orchestrator.run(ingredients, filters)

        return jsonify({
            "success": True,
            **result
        })

    except json.JSONDecodeError as e:
        print(f"[App] JSON parse error: {e}")
        return jsonify({"success": False, "error": "Failed to parse AI response. Please try again."}), 500

    except Exception as e:
        print(f"[App] Unexpected error: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint for Docker/CI monitoring."""
    return jsonify({
        "status": "ok",
        "service": "EZCook API",
        "rag_recipes_loaded": rag_engine.collection.count(),
        "agents": ["IngredientAnalyzer", "RecipeGenerator", "NutritionChefTipAgent"]
    })


# ── Entry point ─────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
