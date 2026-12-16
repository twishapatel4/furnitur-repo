"""Small, fictional furniture catalogue for the demo."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    description: str
    style: str
    color: str
    material: str
    price_inr: int
    dimensions_cm: str
    in_stock: bool
    image_url: str
    image_file: str = ""

    def public(self, score: float | None = None, matched: list[str] | None = None) -> dict:
        result = {
            "id": self.id, "name": self.name, "category": self.category,
            "description": self.description, "style": self.style,
            "color": self.color, "material": self.material,
            "price_inr": self.price_inr, "dimensions_cm": self.dimensions_cm,
            "in_stock": self.in_stock, "image_url": f"/catalog_images/{self.image_file}" if self.image_file else self.image_url,
            "image_file": self.image_file,
        }
        if score is not None:
            result["score"] = round(score, 4)
        if matched is not None:
            result["matched_requirements"] = matched
        return result


PRODUCTS = [
    Product("S-101", "Mira Curved 3-Seater", "sofa", "Curved sofa with soft rounded profile and deep seats", "modern japandi", "beige", "boucle upholstery", 48900, "220 x 92 x 78", True, "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=900", "sofa-01.jpg"),
    Product("S-102", "Nila Compact Sofa", "sofa", "Compact two-seater for apartments, clean minimal lines", "minimalist", "sage green", "woven fabric", 32900, "168 x 86 x 80", True, "https://images.unsplash.com/photo-1550254478-edad40cc5450?w=900", "sofa-02.jpg"),
    Product("S-103", "Arlo Lounge Sofa", "sofa", "Low profile lounge sofa with relaxed cushions", "contemporary", "beige", "velvet", 55900, "232 x 96 x 82", True, "https://images.unsplash.com/photo-1550254478-edad40cc5450?w=900", "sofa-03.jpg"),
    Product("S-104", "Tara Three Seater", "sofa", "Straight-backed family sofa with removable cushions", "scandinavian", "charcoal", "linen blend", 41900, "210 x 90 x 84", True, "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=900", "alt-02.jpg"),
    Product("S-105", "Luma Cloud Sofa", "sofa", "Rounded modular sofa with generous low seating", "modern", "ivory", "textured fabric", 79900, "250 x 105 x 75", True, "https://images.unsplash.com/photo-1550254478-edad40cc5450?w=900", "alt-04.jpg"),
    Product("S-106", "Indigo Studio Sofa", "sofa", "Tailored sofa with slim arms and wooden feet", "mid-century modern", "teal", "cotton blend", 45900, "198 x 88 x 82", True, "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=900", "alt-13.jpg"),
    Product("S-107", "Meera Loveseat", "sofa", "Small-space loveseat with a gently curved back", "contemporary", "sand", "polyester fabric", 27900, "150 x 82 x 78", True, "https://images.unsplash.com/photo-1550254478-edad40cc5450?w=900", "sofa-08.jpg"),
    Product("S-108", "Rhea Sectional", "sofa", "L-shaped sectional with reversible chaise", "modern", "light grey", "performance fabric", 94900, "270 x 165 x 86", True, "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=900", "alt-10.jpg"),
    Product("S-109", "Olive Heritage Sofa", "sofa", "Classic sofa with rolled arms and button detail", "traditional", "black", "velvet", 68900, "216 x 94 x 90", False, "https://images.unsplash.com/photo-1555041469-a586c61ea9bc?w=900", "alt-11.jpg"),
    Product("S-110", "Kora Floor Sofa", "sofa", "Casual low sofa with soft floor-level seating", "bohemian", "brown", "cotton", 23900, "190 x 88 x 68", True, "https://images.unsplash.com/photo-1550254478-edad40cc5450?w=900", "alt-12.jpg"),
    Product("C-201", "Onda Oak Coffee Table", "coffee table", "Organic oval coffee table with rounded edges", "japandi", "natural oak", "solid oak", 18900, "110 x 60 x 38", True, "https://images.unsplash.com/photo-1499933374294-4584851497cc?w=900", "sample4.jpg"),
    Product("C-202", "Rumi Accent Chair", "chair", "Sculptural occasional chair with curved arms", "modern", "beige", "boucle upholstery", 22400, "78 x 76 x 82", True, "https://images.unsplash.com/photo-1567538096630-e0c55bd6374c?w=900", "sample3.jpg"),
    Product("B-301", "Asha Platform Bed", "bed", "Low platform bed with a simple upholstered headboard", "minimalist", "natural oak", "oak and linen", 64900, "190 x 210 x 100", True, "https://images.unsplash.com/photo-1505693416388-ac5ce068fe85?w=900", "sample5.jpg"),
]
