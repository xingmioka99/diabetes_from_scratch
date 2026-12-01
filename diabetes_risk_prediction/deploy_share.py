"""Launch the Gradio app with a temporary public gradio.live link.

Usage:
    python deploy_share.py

Press Ctrl+C in the terminal to stop the host. Restarting generates a NEW
random public URL, so remember to share the updated link.
"""

import importlib.util
import os
import socket
import sys

base_dir = os.path.dirname(os.path.abspath(__file__))
target_app = os.path.join(base_dir, "notebooks", "app.py")

spec = importlib.util.spec_from_file_location("diabetes_gradio_app", target_app)
gradio_app = importlib.util.module_from_spec(spec)
sys.modules["diabetes_gradio_app"] = gradio_app
spec.loader.exec_module(gradio_app)


def find_free_port(start, attempts=20):
    """Return the first port at or after `start` that can be bound locally.

    A previous run that was not shut down cleanly can leave the default port
    held open; Windows-reserved ranges can also block it. Scanning upward
    avoids the "Cannot find empty port" launch error.
    """
    for candidate in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return candidate
    raise OSError(f"No free port found in range {start}-{start + attempts - 1}")


if __name__ == "__main__":
    requested = int(os.getenv("PORT", "7861"))
    port = find_free_port(requested)
    if port != requested:
        print(f"Port {requested} is busy; using {port} instead.", flush=True)
    print("Launching public share link (Ctrl+C to stop)...", flush=True)
    gradio_app.demo.launch(
        share=True,
        inbrowser=False,
        server_name="127.0.0.1",
        server_port=port,
        # Styling comes from the <style> component inside app.py. Passing css=
        # here would also apply it to the run-history page and blank its inputs.
    )
