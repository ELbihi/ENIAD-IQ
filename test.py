"""
Generates a realistic-looking scanned French administrative document.
Adds noise, slight rotation, blur and uneven lighting — like a real scanner.
"""

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random, math, os

def generate_scan(output_path="uploads/scan_reel_001.png"):
    # --- Canvas ---
    W, H = 1240, 1754  # A4 at 150 DPI
    img = Image.new("RGB", (W, H), color=(252, 250, 245))  # slightly off-white paper

    draw = ImageDraw.Draw(img)

    # --- Try to use a real font, fallback to default ---
    try:
        font_title  = ImageFont.truetype("arial.ttf", 28)
        font_body   = ImageFont.truetype("arial.ttf", 22)
        font_small  = ImageFont.truetype("arial.ttf", 18)
    except:
        font_title  = ImageFont.load_default()
        font_body   = ImageFont.load_default()
        font_small  = ImageFont.load_default()

    # --- Document content ---
    lines = [
        ("MINISTÈRE DE L'ÉDUCATION NATIONALE", "title"),
        ("Direction Régionale — Oujda Oriental", "sub"),
        ("", "space"),
        ("NOTE DE SERVICE N° 47/2026", "title"),
        ("", "space"),
        ("Objet : Organisation des examens de fin de semestre", "body"),
        ("Réf   : Circulaire ministérielle n°12/2025", "body"),
        ("Date  : 05 Mai 2026", "body"),
        ("", "space"),
        ("À l'attention de :", "body"),
        ("Tous les chefs d'établissement de la région", "body"),
        ("", "space"),
        ("Monsieur / Madame le(la) Directeur(trice),", "body"),
        ("", "space"),
        ("Dans le cadre de l'organisation des examens de fin de semestre", "body"),
        ("de l'année universitaire 2025-2026, nous vous prions de bien", "body"),
        ("vouloir prendre connaissance des dispositions suivantes :", "body"),
        ("", "space"),
        ("1. Les examens se dérouleront du 15 au 30 juin 2026.", "body"),
        ("2. Les convocations seront transmises aux étudiants avant", "body"),
        ("   le 01 juin 2026 au plus tard.", "body"),
        ("3. Chaque responsable pédagogique devra soumettre les", "body"),
        ("   sujets d'examen au format PDF avant le 10 juin 2026.", "body"),
        ("4. La surveillance sera assurée par les enseignants désignés", "body"),
        ("   selon le planning joint en annexe.", "body"),
        ("", "space"),
        ("Nous comptons sur votre diligence habituelle pour assurer", "body"),
        ("le bon déroulement de cette session d'examens.", "body"),
        ("", "space"),
        ("Veuillez agréer, Madame, Monsieur, l'expression de nos", "body"),
        ("salutations distinguées.", "body"),
        ("", "space"),
        ("", "space"),
        ("Le Directeur Régional", "body"),
        ("", "space"),
        ("Signature et cachet :", "small"),
        ("", "space"),
        ("_______________________", "small"),
        ("Dr. Khalid MANSOURI", "small"),
    ]

    y = 80
    for text, style in lines:
        if style == "space":
            y += 18
            continue
        color = (20, 20, 20)
        if style == "title":
            font, x = font_title, W // 2
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((x - tw // 2, y), text, font=font, fill=color)
            y += 42
        elif style == "sub":
            font, x = font_body, W // 2
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((x - tw // 2, y), text, font=font, fill=(60, 60, 60))
            y += 34
        elif style == "body":
            draw.text((100, y), text, font=font_body, fill=color)
            y += 34
        elif style == "small":
            draw.text((100, y), text, font=font_small, fill=(80, 80, 80))
            y += 28

    # --- Realistic scan effects ---

    # 1. Slight rotation (scanner misalignment)
    angle = random.uniform(-0.8, 0.8)
    img = img.rotate(angle, fillcolor=(245, 243, 238))

    # 2. Add paper texture noise
    import random as rnd
    pixels = img.load()
    for _ in range(W * H // 8):
        x = rnd.randint(0, W - 1)
        y = rnd.randint(0, H - 1)
        noise = rnd.randint(-18, 18)
        r, g, b = pixels[x, y]
        pixels[x, y] = (
            max(0, min(255, r + noise)),
            max(0, min(255, g + noise)),
            max(0, min(255, b + noise)),
        )

    # 3. Slight blur (scanner focus)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    # 4. Uneven lighting (darker corners)
    overlay = Image.new("RGB", (W, H), (0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    for i in range(60):
        alpha = int(i * 1.2)
        ov_draw.rectangle([i, i, W - i, H - i], outline=(alpha, alpha, alpha))
    img = Image.blend(img, overlay, alpha=0.08)

    os.makedirs("uploads", exist_ok=True)
    img.save(output_path, "PNG", dpi=(150, 150))
    print(f"✅ Scan generated → {output_path}")

if __name__ == "__main__":
    generate_scan()