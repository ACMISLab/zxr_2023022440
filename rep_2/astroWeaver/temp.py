# To run this code you need to install the following dependencies:
# pip install google-genai

import base64
import mimetypes
import os
from google import genai
from google.genai import types


def save_binary_file(file_name, data):
    f = open(file_name, "wb")
    f.write(data)
    f.close()
    print(f"File saved to to: {file_name}")


def generate():
    client = genai.Client(
        vertexai=True, # 优先使用vertexai协议访问，稳定性更高
        http_options={
            "base_url": "https://api.openai-proxy.org/google"
        },
        api_key="REDACTED_API_KEY"
    )

    model = "gemini-3-pro-image-preview"
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text="""A highly detailed, academic-style technical infographic comparing four Knowledge Graph extraction methods, focusing on the specific entity "Belopolskya" and the value "71.60 km". The image is divided into four horizontal panels, resembling a scientific paper figure.

**Panel 1 (Top): "AstroWeaver" (The Winner)**
*   **Visual:** A perfect, interconnected knowledge graph structure on a soft green background.
*   **Nodes:** A central large node labeled "**Belopolskya**". It is connected via a solid line labeled "Measurement" to a node labeled "**IRAS**" and another node labeled "**71.60 km**".
*   **Key Detail:** The connection is complete and unbroken. A green badge says "Score: 1".
*   **Text annotation:** "Complete Context: Subject + Source + Value".

**Panel 2 (Middle): "OneKE" (The Failure)**
*   **Visual:** A fragmented graph on a pale red background.
*   **Nodes:** A node labeled "Belopolskya" exists, but it is isolated inside a box labeled "satellites". The value "71.60" is trapped inside a complex JSON-like list structure, making it hard to link directly.
*   **Key Detail:** Visual clutter prevents a clear path. A red cross says "Score: 0".

**Panel 3 (Middle): "OpenIE" (The Missing Subject)**
*   **Visual:** A graph with a critical missing piece on a pale red background.
*   **Nodes:** A node labeled "**71.60 km**" connects to "**diameter**", BUT there is **NO** node for "Belopolskya". The subject is missing.
*   **Key Detail:** A dotted outline of a missing node with a question mark "?" indicates the lost subject.
*   **Text annotation:** "Error: Missing Subject".

**Panel 4 (Bottom): "KGGen" (The Disconnection)**
*   **Visual:** Two separate, unconnected islands of data on a pale red background.
*   **Nodes:** Island A has "**Belopolskya**". Island B has "**71.60 km**". There is a wide gap between them with no connecting line.
*   **Key Detail:** A "broken link" icon 🔗❌ sits in the empty space between the two islands.
*   **Text annotation:** "Error: Disconnected Graph".

**Overall Style:** High-resolution data visualization, clean vector art style, white and light grey UI elements, professional font (Helvetica/Roboto), suitable for a Computer Science publication."""),
            ],
        ),
    ]
    generate_content_config = types.GenerateContentConfig(
        response_modalities=[
            "IMAGE",
            "TEXT",
        ],
        image_config=types.ImageConfig(
            image_size="1K",
        ),
    )

    file_index = 0
    for chunk in client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=generate_content_config,
    ):
        if (
            chunk.candidates is None
            or chunk.candidates[0].content is None
            or chunk.candidates[0].content.parts is None
        ):
            continue
        if chunk.candidates[0].content.parts[0].inline_data and chunk.candidates[0].content.parts[0].inline_data.data:
            file_name = f"ENTER_FILE_NAME_{file_index}"
            file_index += 1
            inline_data = chunk.candidates[0].content.parts[0].inline_data
            data_buffer = inline_data.data
            file_extension = mimetypes.guess_extension(inline_data.mime_type)
            save_binary_file(f"{file_name}{file_extension}", data_buffer)
        else:
            print(chunk.text)

if __name__ == "__main__":
    generate()
