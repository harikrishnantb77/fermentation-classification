import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from . import model_loader


@require_http_methods(["GET"])
def health(request):
    """GET /api/health — Health check + model status."""
    rf = model_loader.get_rf_model()
    tf = model_loader.get_transformer_model()
    return JsonResponse({
        "status": "ok",
        "models": {
            "random_forest": "loaded" if rf is not None else "unavailable",
            "transformer_array": "loaded" if tf is not None else "unavailable",
        },
    })


@csrf_exempt
@require_http_methods(["POST"])
def predict(request):
    """
    POST /api/predict
    Body: { "molecule_name": "glucose" }

    Full pipeline:
      name → SMILES (PubChem)
      → classify pathway (RF)
      → pathway search (Transformer)
      → convert all SMILES outputs back to names

    Returns everything the frontend needs.
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    molecule_name = body.get("molecule_name", "").strip()
    if not molecule_name:
        return JsonResponse({"error": "Missing 'molecule_name'"}, status=400)

    result = model_loader.predict_from_name(molecule_name)
    if "error" in result:
        return JsonResponse(result, status=400)

    return JsonResponse(result)


@csrf_exempt
@require_http_methods(["POST"])
def classify(request):
    """
    POST /api/classify
    Body: { "reaction_smiles": "A.B >> C.D" }

    Classifies a reaction into one of the 4 pathways.
    Converts SMILES in the output to human-readable names.
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    reaction_smiles = body.get("reaction_smiles", "").strip()
    if not reaction_smiles or ">>" not in reaction_smiles:
        return JsonResponse(
            {"error": "Missing or invalid 'reaction_smiles'. Must contain '>>'"},
            status=400,
        )

    result = model_loader.classify_reaction(reaction_smiles)
    if "error" in result:
        return JsonResponse(result, status=503)

    return JsonResponse(result)


@csrf_exempt
@require_http_methods(["POST"])
def search(request):
    """
    POST /api/search
    Body: { "reactant_name": "glucose", "product_name": "pyruvate" }
      OR  { "reactant_smiles": "...", "product_smiles": "..." }

    Searches for a multi-step pathway between two compounds.
    Accepts either molecule names (converted via PubChem) or raw SMILES.
    All SMILES in the output are converted to human-readable names.
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    # Prefer names, fall back to raw SMILES
    reactant_name = body.get("reactant_name", "").strip()
    product_name = body.get("product_name", "").strip()

    if reactant_name and product_name:
        result = model_loader.search_pathway_by_names(reactant_name, product_name)
    else:
        reactant_smiles = body.get("reactant_smiles", "").strip()
        product_smiles = body.get("product_smiles", "").strip()
        if not reactant_smiles:
            return JsonResponse(
                {"error": "Provide 'reactant_name' or 'reactant_smiles'"}, status=400
            )
        if not product_smiles:
            return JsonResponse(
                {"error": "Provide 'product_name' or 'product_smiles'"}, status=400
            )
        result = model_loader.search_pathway(reactant_smiles, product_smiles)

    if "error" in result:
        status = 400 if "Could not find" in result["error"] else 503
        return JsonResponse(result, status=status)

    return JsonResponse(result)


@csrf_exempt
@require_http_methods(["POST"])
def search_detailed(request):
    """
    POST /api/search-detailed
    Body (names):
      {
        "reactant_name": "Pyruvate",
        "product_name": "Succinate",
        "expected_type": "multi-step",
        "expected_max_steps": 5
      }
    OR Body (SMILES):
      {
        "reactant_smiles": "...",
        "product_smiles": "...",
        "expected_type": "multi-step",
        "expected_max_steps": 5
      }

    Returns full detailed payload (reactant/product metadata, MLP top-3,
    per-step enzyme/rule/carbon/similarity, chemical validity summary).
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    expected_type = body.get("expected_type", "multi-step")
    expected_max_steps = body.get("expected_max_steps", 5)

    reactant_name = body.get("reactant_name", "").strip()
    product_name = body.get("product_name", "").strip()

    if reactant_name and product_name:
        result = model_loader.search_pathway_detailed_by_names(
            reactant_name,
            product_name,
            expected_type=expected_type,
            expected_max_steps=expected_max_steps,
        )
    else:
        reactant_smiles = body.get("reactant_smiles", "").strip()
        product_smiles = body.get("product_smiles", "").strip()

        if not reactant_smiles:
            return JsonResponse(
                {"error": "Provide 'reactant_name' or 'reactant_smiles'"}, status=400
            )
        if not product_smiles:
            return JsonResponse(
                {"error": "Provide 'product_name' or 'product_smiles'"}, status=400
            )

        result = model_loader.search_pathway_detailed(
            reactant_smiles,
            product_smiles,
            expected_type=expected_type,
            expected_max_steps=expected_max_steps,
        )

    if "error" in result:
        status = 400 if "Could not find" in result["error"] else 503
        return JsonResponse(result, status=status)

    return JsonResponse(result)
