from PIL import Image, ImageDraw
import os, random

out_dir = r'D:\handwritten-ocr\data\raw\images'
os.makedirs(out_dir, exist_ok=True)

words = ['hello','world','test','ocr','doodle','text','hand','write','sample','train']
lines = []

for i in range(200):
    word = random.choice(words)
    img = Image.new('L', (len(word)*14 + 10, 32), color=255)
    draw = ImageDraw.Draw(img)
    draw.text((4, 4), word, fill=0)
    fname = f'sample_{i:04d}.png'
    img.save(os.path.join(out_dir, fname))
    lines.append(f'{fname}\t{word}')

with open(r'D:\handwritten-ocr\data\raw\train_labels.txt', 'w') as f:
    f.write('\n'.join(lines))

print('Done — 200 samples generated')