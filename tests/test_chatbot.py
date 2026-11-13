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


if __name__ == "__main__":
    unittest.main()
