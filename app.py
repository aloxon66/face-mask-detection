import gradio as gr

from detector import annotate


def predict(image):
    if image is None:
        return None, "No image provided."
    out, results = annotate(image.copy())
    if not results:
        return out, "No face detected."
    return out, "\n".join(results)


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(sources=["webcam", "upload"], type="numpy",
                    label="Take a photo or upload one"),
    outputs=[gr.Image(label="Result"), gr.Textbox(label="Predictions")],
    title="Face Mask Detection",
    description=("MobileNetV2 transfer learning + OpenCV face detector. "
                 "Take a photo with your webcam or upload an image."),
    
)

if __name__ == "__main__":
    demo.launch()
