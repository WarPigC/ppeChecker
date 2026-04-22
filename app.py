import gradio as gr
from ultralytics import YOLO
import numpy as np

# Load the exported ONNX model
model = YOLO("ppe_model.onnx", task="detect")

def predict(image):
    if image is None:
        return None
        
    # Run inference
    results = model(image)
    
    # Get the first result and plot detections
    result = results[0]
    im_array = result.plot()
        
    return im_array

# Custom CSS for a premium, classy look
css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');

.container { 
    max-width: 1000px; 
    margin: auto; 
    font-family: 'Inter', sans-serif;
}
.header { 
    text-align: center; 
    margin-bottom: 3rem; 
    padding: 2rem 0;
}
.header h1 { 
    font-size: 3rem; 
    color: #1a202c; 
    letter-spacing: -0.02em;
    margin-bottom: 0.5rem;
    font-weight: 700;
}
.header p { 
    font-size: 1.2rem; 
    color: #4a5568; 
    font-weight: 400;
}
.section-title {
    font-size: 1.5rem;
    color: #2d3748;
    margin-bottom: 1rem;
    font-weight: 600;
}
.footer { 
    text-align: center; 
    margin-top: 3rem; 
    font-size: 0.8rem; 
    color: #a0aec0; 
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
"""

with gr.Blocks(elem_classes="container") as demo:
    # Header Section
    with gr.Column(elem_classes="header"):
        gr.Markdown("# PPE Safety Checker")
        gr.Markdown("Advanced computer vision for industrial safety compliance and protective equipment monitoring.")

    with gr.Row():
        # Input Column
        with gr.Column(scale=1):
            gr.Markdown("### Input Source", elem_classes="section-title")
            with gr.Tabs() as tabs:
                with gr.TabItem("Real-time Webcam", id=0):
                    # Enable streaming for real-time detection
                    input_cam = gr.Image(sources=["webcam"], type="pil", label="Live Interface", streaming=True)
                    gr.Markdown("*Camera feed is processed automatically in real-time.*")
                with gr.TabItem("Image Upload", id=1):
                    input_file = gr.Image(sources=["upload"], type="pil", label="Static Analysis")
                    run_btn = gr.Button("Analyze Uploaded Image", variant="primary", size="lg")
            
            clear_btn = gr.Button("Reset Interface", variant="secondary")

        # Output Column
        with gr.Column(scale=1):
            gr.Markdown("### Analysis Results", elem_classes="section-title")
            output_img = gr.Image(label="Annotated Result", interactive=False)
            
            with gr.Accordion("Technical Specifications", open=False):
                gr.Markdown("""
                **Classification Categories:**
                - Helmet (Hard Hat)
                - Vest (Safety Vest)
                - Human (Person)
                - No-Helmet
                
                *Deployment: YOLO ONNX Framework*
                """)

    # Footer
    gr.Markdown("---")
    gr.Markdown("© 2024 PPE Checker | Powered by Advanced Computer Vision", elem_classes="footer")

    # Real-time Webcam Logic
    input_cam.stream(
        fn=predict,
        inputs=input_cam,
        outputs=output_img,
        stream_every=0.1 # Adjusted for balance between speed and lag
    )

    # Static File Logic
    run_btn.click(
        fn=predict,
        inputs=input_file,
        outputs=output_img
    )
    
    def clear_all():
        return None, None, None
        
    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[input_cam, input_file, output_img]
    )

if __name__ == "__main__":
    demo.launch(css=css, theme=gr.themes.Soft())
