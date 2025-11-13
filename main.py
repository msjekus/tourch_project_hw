import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

model_id = "runwayml/stable-diffusion-v1-5"

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
)
pipe = pipe.to(device)

# prompt = """
# A futuristic cityscape at sunset, with flying cars and
# towering skyscrapers, digital art
# """
# prompt = """
# giant floating island with waterfalls falling into the clouds below,
# lush green forests, ancient stone ruins covered in ivy, glowing blue flowers,
# soft golden sunrise light
 # """
# prompt = """
# “A cyberpunk warrior woman standing on a rooftop under the rain,
#  holding a glowing katana, with a futuristic neon city skyline in
#  the background, cinematic lighting, realistic reflections on wet surfaces,
#  detailed armor with glowing circuits, dark purple and blue tones, dramatic composition,
#  ultra realistic
#  """
prompt = """
Sunrise on the ocean shore, golden sunlight reflecting on gentle waves, 
a tall palm tree leaning over the water, soft pastel colors in the sky,
detailed sand with seashells and small rocks, tranquil and peaceful atmosphere,
high resolution, photorealistic
"""
# image =pipe(prompt).images[0]
images =pipe(
    prompt,
    height=1024,
    width=1024,
    negative_prompt ="blurry deformed low res,",
).images
image = images[0]
image.save("ocean2.png")
image.show()
print(images)
print(len(images))


