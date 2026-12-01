import importlib.util
import os
import sys

base_dir = os.path.dirname(os.path.abspath(__file__))
target_app = os.path.join(base_dir, 'notebooks', 'app.py')

spec = importlib.util.spec_from_file_location("diabetes_gradio_app", target_app)
diabetes_gradio_app = importlib.util.module_from_spec(spec)
sys.modules["diabetes_gradio_app"] = diabetes_gradio_app
spec.loader.exec_module(diabetes_gradio_app)

if __name__ == '__main__':
    port = int(os.getenv("PORT", "7860"))
    print(f"Launching Gradio Diabetes Risk Prediction App on port {port}...")
    # Styling is injected by notebooks/app.py itself. Passing css= here would
    # also apply it to the run-history page and blank out saved values.
    diabetes_gradio_app.demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        inbrowser=False,
        run_history=True,
        footer_links=["settings", "runs"],
    )
