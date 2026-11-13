import unittest

from backend.chatbot import chat_response, retrieve_tools


class ChatbotTests(unittest.TestCase):
    def test_standalone_greeting_returns_service_introduction(self):
        for greeting in ("Hello", "hyy", "what up"):
            with self.subTest(greeting=greeting):
                result = chat_response(greeting, lambda *_: self.fail("A greeting must not run a model"))
                self.assertEqual(result["status"], "information")
                self.assertEqual(len(result["assistant_response"]["available_services"]), 7)

    def test_retrieves_crop_forecast_for_demand_and_price(self):
        self.assertEqual(
            retrieve_tools("forecast demand and price for tomato")[0].key,
            "smart_crop_distribution_transparency",
        )

    def test_asks_for_missing_fair_price_inputs(self):
        result = chat_response("What is the fair price for tomato?", lambda *_: {})
        self.assertEqual(result["status"], "clarification_needed")
        self.assertEqual(result["tool"], "intelligent_price_prediction")
        self.assertIn("district", result["missing_fields"])

    def test_executes_valid_crop_forecast_command(self):
        calls = []
        result = chat_response(
            "Forecast demand and price for crop Tomato in district Madurai, grade A",
            lambda key, values: calls.append((key, values)) or {"prediction": 1},
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["assistant_response"]["title"], "Crop demand and price forecast")
        self.assertEqual(calls[0][0], "smart_crop_distribution_transparency")
        self.assertEqual(calls[0][1]["district"], "Madurai")

    def test_general_market_demand_uses_history_without_crop_or_district(self):
        orders = [{"Order_ID": "order-1"}]
        calls = []

        result = chat_response(
            "Give me market demand prediction",
            lambda key, values: calls.append((key, values))
            or {
                "forecast_month": "July 2026",
                "order_count": 1,
                "history_months": 6,
                "overall_crop_ranking": [{"Crop_Name": "Tomato"}],
            },
            {"orders": orders},
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, [("market_demand_prediction", {"orders": orders})])

    def test_general_market_demand_explains_history_requirement(self):
        result = chat_response("Give me market demand prediction", lambda *_: {})

        self.assertEqual(result["status"], "clarification_needed")
        self.assertEqual(result["missing_fields"], ["orders"])
        self.assertIn("without you choosing one", result["message"])

    def test_specific_crop_prediction_only_asks_for_district(self):
        result = chat_response("Give me banana prediction", lambda *_: {})

        self.assertEqual(result["status"], "clarification_needed")
        self.assertEqual(result["tool"], "smart_crop_distribution_transparency")
        self.assertEqual(result["provided_fields"]["crop_name"], "Banana")
        self.assertEqual(result["missing_fields"], ["district"])

    def test_specific_crop_prediction_uses_given_district(self):
        calls = []
        result = chat_response(
            "Give me banana prediction in Nashik",
            lambda key, values: calls.append((key, values))
            or {
                "crop_name": "Banana",
                "district": "Nashik",
                "predicted_demand_kg": 100,
                "predicted_price_inr_per_kg": 20,
                "total_lot_value_inr": 2000,
                "delivery_zone": "Western",
            },
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls[0][0], "smart_crop_distribution_transparency")
        self.assertEqual(calls[0][1]["crop_name"], "Banana")
        self.assertEqual(calls[0][1]["district"], "Nashik")


if __name__ == "__main__":
    unittest.main()
