# Prediction API

The HTTP service is implemented in `backend/api.py`. Start it from the project
root with:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Set `--host 0.0.0.0` in a container or deployment so the service is reachable
outside the local machine. The interactive OpenAPI page is at
`http://localhost:8000/docs`; health and route inventory are available at
`/health` and `/api/v1/tasks`.
For browser clients, configure `AGRI_API_CORS_ORIGINS` as a comma-separated
list of allowed origins; it defaults to `*` with credentials disabled.

## Route names

Use the deployment base URL followed by one of these paths. Prediction requests
use `POST` unless noted.

| Task | Route |
|---|---|
| Market demand prediction | `/api/v1/market-demand-prediction` |
| Intelligent price prediction | `/api/v1/intelligent-price-prediction` |
| Seasonal price analysis | `/api/v1/seasonal-price-analysis` |
| Smart field monitoring | `/api/v1/smart-field-monitoring` |
| Smart irrigation and fertigation | `/api/v1/smart-irrigation-fertigation` |
| AI buyer recommendation | `/api/v1/ai-buyer-recommendation` |
| Smart crop distribution transparency | `/api/v1/smart-crop-distribution-transparency` |
| Task input metadata | `GET /api/v1/tasks/{task_key}/schema` |
| Natural-language tool router | `POST /api/v1/chat` |

For example, if the deployment base URL is `https://api.example.com`, market
demand predictions are sent to
`https://api.example.com/api/v1/market-demand-prediction`.

## Request contracts

- **Demand:** `{"orders": [...]}` where each item is a `Buyer_Orders` row.
  At minimum the history must include `Order_ID`, `Order_Date`, `District`,
  `Crop_Name`, `Order_Quantity`, and `Unit`; the API validates the order history
  and requires six months per crop/district series.
- **Fair price:** `crop_name`, `district`, `cost_per_unit`, `order_quantity`,
  and `unit` (`kg`, `quintal`, or `tonne`); `expected_selling_price` and
  `prediction_date` are optional.
- **Seasonal price:** same fields as fair price, plus optional `year`. It runs
  the fair-price model for every month. The dedicated seasonal model folder is
  empty, so this route explicitly reports that it uses the fair-price bundle.
- **Field monitoring:** `{"features": {...}}` with exact feature names. The
  training script declares `Soil_Moisture`, `Soil_Temperature`,
  `Atmospheric_Temperature`, `Atmospheric_Pressure`, `pH`, `EC`, `N`, `P`, `K`,
  and `Air_Humidity`.
- **Irrigation/fertigation:** `{"features": {...}}` keyed by the fitted
  model's input feature names. Query the schema endpoint for the loaded model's
  required names.
- **Buyer recommendation:** either provide `lot_id`, or provide a custom lot
  using `crop_name`, `grade`, `quantity_kg`, `expected_price_per_kg`, and
  `district`. `top_k` is between 1 and 50.
- **Crop forecast:** `crop_name` and `district`, with optional `grade`,
  `delivery_zone`, `buyer_type`, and ISO `delivery_date`.

Model files are discovered from `backend/models/<task_key>/`; keep one trusted
`.joblib`, `.pkl`, or `.pickle` artifact in each folder. Missing or incompatible
artifacts return an explicit `503` response rather than a made-up prediction.
Pickle/joblib files can execute code when loaded, so only deploy trusted files.

The field-monitoring and irrigation artifacts must be saved with a scikit-learn
version compatible with the deployed runtime. The current files were serialized
with scikit-learn 1.2.2 and cannot be loaded by the project's pinned 1.7.2
runtime. Retrain and resave those models with scikit-learn 1.7.2 before their
schema and prediction endpoints can return results; moving the files or
changing their extensions will not fix this incompatibility. The seasonal
price route intentionally reuses the fair-price model and does not require a
separate seasonal artifact. The crop forecast bundle predicts demand and
clearing price; it is not a distribution classification model.

The buyer-matching service also uses the model in
`backend/models/ai_buyer_recommendation/` when its package-local
`task_buyer_matching/task_6_buyer_matching/models/buyer_matcher.pkl` is absent.
For Render, install the root `requirements.txt` and start the main API with
`python -m uvicorn backend.api:app --host 0.0.0.0 --port $PORT`.

## Chat/RAG tool layer

`POST /api/v1/chat` is a lightweight retrieval-augmented command layer over
the seven routes. It retrieves the most relevant task contract, extracts only
explicit values from the command, asks for missing required values, and then
dispatches to the same prediction implementation as the selected endpoint. It
does not fabricate a prediction if a model is unavailable or data is missing.

For example:

```json
{"command":"Forecast demand and price for crop Tomato in district Madurai, grade A"}
```

returns the selected route, extracted request, and the crop forecast response.
Every successful response also has an `assistant_response` object with a short
title, plain-language summary, and useful highlights for a chat interface; the
unmodified API payload remains available in `result`. A standalone greeting
such as `hello` returns an introduction and the seven available services, and
does not invoke a model.
For fair-price requests, include crop, district, production cost, order
quantity, and unit, for example: `Fair price for crop Tomato in district
Nagpur, cost 20, quantity 5 kg`.

General market-demand requests forecast across all crops and districts; they do
not require choosing a crop or district. The Streamlit client supplies the
project's `Buyer_Orders` history automatically. Direct API callers must include
that history in `context.orders`. A crop-specific request such as `Banana
prediction` uses the crop forecast and asks for a district if one is missing;
`Banana prediction in Nashik` supplies both values.

For requests whose inputs are arrays or full feature maps, send those through
the optional `context` object rather than trying to put them into a sentence:

```json
{"command":"Forecast market demand", "context":{"orders":[...]}}
```

This baseline has no LLM dependency, so it starts reliably on a small Render
instance. A ~0.5B instruction model is best run as a separate inference
service and used only to improve field extraction; it must not be allowed to
choose arbitrary URLs or bypass this server-side schema validation.
