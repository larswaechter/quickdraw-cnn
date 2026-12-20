from io import BytesIO
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

OUTPUT_SIZE = (28, 28)
LINE_WIDTH = 3


class ImageData(BaseModel):
    # [[[x1, ..., xn], [y1, ..., yn]], ...]
    strokes: list[Annotated[list[list[float]], Field(min_length=2, max_length=2)]]
    # [left, top, right, bottom]
    box: Annotated[list[float], Field(min_length=4, max_length=4)]


app = FastAPI()


@app.post("/transform")
def transform(image_data: ImageData):
    try:
        img = transform_img(image_data.strokes, image_data.box)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


def transform_img(strokes, box):
    width = round(box[2] - box[0])
    height = round(box[3] - box[1])
    if width <= 0 or height <= 0:
        raise ValueError("Bounding box must have a positive size")

    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)

    for xs, ys in strokes:
        positions = list(zip(xs, ys))
        if len(positions) == 1:  # single click -> draw a dot
            positions *= 2
        if positions:
            draw.line(positions, fill=(0, 0, 0), width=LINE_WIDTH)

    return image.resize(OUTPUT_SIZE)


# Must be registered last so it doesn't shadow the API routes
app.mount("/", StaticFiles(directory="static", html=True), name="static")
