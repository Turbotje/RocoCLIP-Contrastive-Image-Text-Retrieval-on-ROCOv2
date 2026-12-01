from PIL import Image

from rocov2clip.data import PadToSquare



def test_pad_to_square_keeps_content_and_is_square() -> None:
    img = Image.new("L", (600, 200), color=0)
    # Place a bright patch near the center so padding symmetry is checkable
    for x in range(290, 310):
        for y in range(90, 110):
            img.putpixel((x, y), 255)

    out = PadToSquare()(img)
    assert out.size == (600, 600)
    assert out.getpixel((300, 300)) == 255


