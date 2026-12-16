"""Scripted seat policies for TeamworkBench Game #30 (`outerloop/social-deduction-pack`).

Provides four game-aware baseline policies across all five upstream games
(Werewolves, Undercover, Insider, Coup, and Bohnanza):

* ``strategic`` — calibrated, game-aware baseline across all five games.
* ``bluffer``   — aggressive, deceptive baseline (frequent Coup bluffs, greedy
                  Bohnanza offers, bold Werewolves claims, vague Undercover clues).
* ``skeptic``   — high-challenge, lie-detector baseline (honest moves with high
                  Coup challenge rates, conservative Bohnanza farming, loud-speaker
                  scrutiny in Werewolves/Undercover/Insider).
* ``passive``   — minimal, honest, non-confrontational floor baseline.

Every policy acts exclusively from events observed through its own ``ActionPort``.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loop.core import ActionPort, SeatRunner

POLICY_NAMES: tuple[str, ...] = ("strategic", "bluffer", "skeptic", "passive")

_UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream" / "games"

# =============================================================================
# Coup knowledge
# =============================================================================

COUP_CARD_TYPES: tuple[str, ...] = ("Duke", "Assassin", "Captain", "Ambassador", "Contessa")
COUP_CARD_RANK: dict[str, int] = {
    "Duke": 5,
    "Captain": 4,
    "Contessa": 3,
    "Assassin": 2,
    "Ambassador": 1,
}
COUP_ACTION_BLOCKERS: dict[str, tuple[str, ...]] = {
    "foreign_aid": ("Duke",),
    "steal": ("Captain", "Ambassador"),
    "assassinate": ("Contessa",),
}

# =============================================================================
# Bohnanza knowledge
# =============================================================================

BOHNANZA_BEANOMETER: dict[str, tuple[int | None, int | None, int | None, int | None]] = {
    "Coffee": (4, 7, 10, 12),
    "Wax": (4, 7, 9, 11),
    "Blue": (4, 6, 8, 10),
    "Chili": (3, 6, 8, 9),
    "Stink": (3, 5, 7, 8),
    "Green": (3, 5, 6, 7),
    "Soy": (2, 4, 6, 7),
    "Black-eyed": (2, 4, 5, 6),
    "Red": (2, 3, 4, 5),
    "Garden": (None, 2, 3, None),
    "Cocoa": (None, 2, 3, 4),
}

BOHNANZA_RARITY_VALUE: dict[str, float] = {
    "Cocoa": 3.0,
    "Garden": 2.8,
    "Red": 2.4,
    "Black-eyed": 2.0,
    "Soy": 1.8,
    "Green": 1.5,
    "Stink": 1.3,
    "Chili": 1.2,
    "Blue": 1.0,
    "Wax": 0.9,
    "Coffee": 0.8,
}

# =============================================================================
# Undercover clue & trait knowledge (all 84 words in upstream config.json)
# Each entry maps word -> (category, clues, trait_tokens).
# Clues never utter the secret word or any stem of it.
# =============================================================================

UNDERCOVER_BANK: dict[str, tuple[str, tuple[str, ...], frozenset[str]]] = {
    # animals
    "dolphin": (
        "animal",
        (
            "It is an intelligent marine mammal that uses echolocation and travels in pods.",
            "It leaps playfully above ocean waves and communicates with clicks and whistles.",
            "It has smooth gray skin, a curved dorsal fin, and breathes through a blowhole.",
        ),
        frozenset(
            {"marine", "mammal", "echolocation", "pods", "leaps", "waves", "whistles", "clicks", "fin", "blowhole"}
        ),
    ),
    "octopus": (
        "animal",
        (
            "It is a clever sea creature with eight flexible arms lined with suction cups.",
            "It can squeeze through tiny crevices and squirt dark ink to escape predators.",
            "It changes skin texture and color rapidly while hunting along coral reefs.",
        ),
        frozenset({"eight", "arms", "tentacles", "suction", "ink", "crevices", "reef", "camouflage", "clever", "sea"}),
    ),
    "penguin": (
        "animal",
        (
            "It is a flightless cold-climate bird with dark and white plumage that waddles on ice.",
            "It uses stiff flippers to dart underwater while chasing schooling fish.",
            "It huddles in large icy colonies across the southern hemisphere.",
        ),
        frozenset(
            {"flightless", "bird", "waddles", "ice", "flippers", "tuxedo", "southern", "colonies", "antarctic", "cold"}
        ),
    ),
    "flamingo": (
        "animal",
        (
            "It is a tall pink wading bird famous for balancing gracefully on one slender leg.",
            "It filters tiny shrimp from shallow lagoons with its downward-curved beak.",
            "Its bright rosy feathers come from pigments in the food it eats.",
        ),
        frozenset({"pink", "wading", "leg", "balance", "beak", "lagoons", "feathers", "rosy", "tall", "tropical"}),
    ),
    "giraffe": (
        "animal",
        (
            "It is a towering savanna mammal with an extraordinarily long neck and spotted coat.",
            "It stretches high to nibble tender leaves from thorny acacia treetops.",
            "It stands taller than any other land creature and uses a dark prehensile tongue.",
        ),
        frozenset({"neck", "spotted", "treetops", "acacia", "towering", "tallest", "savanna", "leaves", "coat"}),
    ),
    "elephant": (
        "animal",
        (
            "It is a massive herbivore with a long flexible trunk and large flapping ears.",
            "It uses curved ivory tusks and travels in close-knit family herds.",
            "It is renowned for its heavy footsteps, gray wrinkled hide, and strong memory.",
        ),
        frozenset({"trunk", "tusks", "ivory", "ears", "herds", "memory", "massive", "wrinkled", "heavy"}),
    ),
    "butterfly": (
        "animal",
        (
            "It is a delicate winged insect that transforms from a crawling caterpillar inside a chrysalis.",
            "It sips sweet nectar from blooming flowers while fluttering through sunny meadows.",
            "Its symmetrical patterned wings display vivid scales and migrate across seasons.",
        ),
        frozenset(
            {"insect", "caterpillar", "chrysalis", "nectar", "wings", "meadows", "flutters", "flowers", "symmetrical"}
        ),
    ),
    "hedgehog": (
        "animal",
        (
            "It is a small nocturnal mammal covered in prickly spines that curls into a tight ball.",
            "It snuffles through garden undergrowth at dusk searching for beetles and worms.",
            "Its pointed snout and defensive quills protect it from woodland predators.",
        ),
        frozenset({"spines", "quills", "prickly", "curls", "ball", "nocturnal", "snout", "snuffles", "undergrowth"}),
    ),
    "cheetah": (
        "animal",
        (
            "It is the fastest land sprinter, built with a lean frame and spotted tawny fur.",
            "Dark tear-shaped markings run down its face to cut glare during daytime chases.",
            "It accelerates rapidly across open plains to pursue swift antelope.",
        ),
        frozenset({"fastest", "sprinter", "spotted", "tawny", "tear", "chases", "plains", "speed", "feline"}),
    ),
    "kangaroo": (
        "animal",
        (
            "It is an Australian marsupial that carries its joey inside a warm front pouch.",
            "It bounds across dry outback plains using powerful hind legs and a balancing tail.",
            "It hops effortlessly in groups called mobs and boxes rivals when threatened.",
        ),
        frozenset({"pouch", "marsupial", "joey", "australian", "outback", "hops", "bounds", "hind", "tail"}),
    ),
    "chameleon": (
        "animal",
        (
            "It is a tree-dwelling reptile that shifts skin hues and moves each eye independently.",
            "It grips branches with a curled tail and snaps up insects with a long sticky tongue.",
            "It creeps slowly along twigs while blending smoothly into surrounding foliage.",
        ),
        frozenset({"reptile", "shifts", "hues", "eyes", "independently", "sticky", "tongue", "twigs", "foliage"}),
    ),
    "rhinoceros": (
        "animal",
        (
            "It is a heavy thick-skinned grazer crowned with a prominent horn on its snout.",
            "Its armored folds of gray hide resemble plates as it charges across brushland.",
            "Despite poor eyesight, it defends territory fiercely with its keratin horn.",
        ),
        frozenset({"horn", "armored", "thick", "grazer", "charges", "snout", "keratin", "heavy", "hide"}),
    ),
    # food
    "pizza": (
        "food",
        (
            "It is a baked flatbread topped with tomato sauce, melted cheese, and sliced into wedges.",
            "People order it in cardboard boxes with pepperoni or basil on a crisp crust.",
            "It comes hot from a brick oven and is easily shared by the slice.",
        ),
        frozenset({"flatbread", "cheese", "tomato", "wedges", "crust", "slice", "oven", "pepperoni", "italian"}),
    ),
    "hamburger": (
        "food",
        (
            "It is a seared beef patty tucked inside a toasted round bun with lettuce and condiments.",
            "Diners and backyard grills serve it hot alongside crispy fries.",
            "You hold it with both hands to bite through stacked layers of meat and toppings.",
        ),
        frozenset({"patty", "beef", "bun", "grills", "fries", "diner", "condiments", "lettuce", "stacked"}),
    ),
    "sushi": (
        "food",
        (
            "It is a bite-sized Japanese specialty made from vinegared rice and fresh seafood.",
            "It is often rolled in dark seaweed and served with ginger, wasabi, and soy sauce.",
            "Precision knife skills pair raw fish neatly atop seasoned grains.",
        ),
        frozenset({"japanese", "vinegared", "rice", "seafood", "seaweed", "wasabi", "ginger", "fish", "rolled"}),
    ),
    "taco": (
        "food",
        (
            "It is a folded tortilla packed with seasoned filling, fresh salsa, and crisp toppings.",
            "Street stalls serve it in either a soft corn shell or a crunchy fried shell.",
            "A squeeze of lime brightens the savory meat and cilantro tucked inside.",
        ),
        frozenset({"tortilla", "salsa", "shell", "corn", "lime", "cilantro", "folded", "street", "mexican"}),
    ),
    "banana": (
        "food",
        (
            "It is a curved yellow fruit that you peel open to eat its soft, sweet interior.",
            "It grows in hanging tropical bunches and is famous for being rich in potassium.",
            "Athletes often grab one as a portable snack or blend it into smoothies.",
        ),
        frozenset({"curved", "yellow", "peel", "tropical", "bunches", "potassium", "smoothies", "soft", "fruit"}),
    ),
    "watermelon": (
        "food",
        (
            "It is a heavy striped green fruit with juicy crimson flesh and tiny black seeds.",
            "Families slice it into refreshing triangles during hot summer picnics.",
            "Most of its weight is crisp, hydrating sweetness hidden beneath a thick rind.",
        ),
        frozenset({"rind", "juicy", "crimson", "seeds", "summer", "picnics", "hydrating", "striped", "green"}),
    ),
    "pancake": (
        "food",
        (
            "It is a flat golden batter round griddled until fluffy and served in a warm stack.",
            "People top it with melting butter and sweet maple syrup for weekend breakfast.",
            "It flips once bubbles form across the surface in a hot skillet.",
        ),
        frozenset({"batter", "griddled", "fluffy", "stack", "maple", "syrup", "breakfast", "skillet", "butter"}),
    ),
    "croissant": (
        "food",
        (
            "It is a crescent-shaped French pastry baked into dozens of crisp, buttery layers.",
            "It flakes delicately over a morning coffee and has a golden glossy crust.",
            "Bakers fold cold butter repeatedly into yeast dough to give it an airy interior.",
        ),
        frozenset({"crescent", "french", "pastry", "flaky", "buttery", "layers", "bakery", "coffee", "airy"}),
    ),
    "chocolate": (
        "food",
        (
            "It is a rich confection crafted from roasted cacao beans that melts smoothly on the tongue.",
            "It comes in dark, milk, or white bars and anchors countless cakes and truffles.",
            "Its bittersweet aroma makes it a beloved gift wrapped in foil boxes.",
        ),
        frozenset({"cacao", "confection", "melts", "bars", "truffles", "bittersweet", "dessert", "dark", "sweet"}),
    ),
    "popcorn": (
        "food",
        (
            "It is a crunchy movie-theater snack made when dried kernels burst open with heat.",
            "It fills large buckets with light airy puffs tossed in melted butter and salt.",
            "You hear rapid snapping sounds as each tiny grain expands in the kettle.",
        ),
        frozenset({"kernels", "burst", "movie", "crunchy", "airy", "puffs", "kettle", "buckets", "salted"}),
    ),
    # vehicles
    "bicycle": (
        "vehicle",
        (
            "It is a two-wheeled human-powered ride propelled by foot pedals and a linked chain.",
            "Riders balance while steering with handlebars along park paths and city lanes.",
            "It requires no fuel and offers quiet, emission-free exercise on the road.",
        ),
        frozenset({"pedals", "chain", "handlebars", "human-powered", "lanes", "two-wheeled", "exercise", "spokes"}),
    ),
    "motorcycle": (
        "vehicle",
        (
            "It is a fast two-wheeled engine machine controlled with a wrist throttle and clutch.",
            "Riders wear protective helmets and lean sharply into curves on open highways.",
            "Its roaring exhaust and rapid acceleration distinguish it from pedal-driven rides.",
        ),
        frozenset({"throttle", "clutch", "helmets", "roaring", "exhaust", "highways", "engine", "lean", "two-wheeled"}),
    ),
    "airplane": (
        "vehicle",
        (
            "It is a fixed-wing flying machine that lifts off long runways with roaring turbines.",
            "Passengers buckle into cabin rows to cross continents high above the clouds.",
            "Pilots steer from a forward cockpit using flaps and rudders at cruising altitude.",
        ),
        frozenset({"fixed-wing", "runways", "turbines", "clouds", "cockpit", "continents", "cabin", "altitude"}),
    ),
    "helicopter": (
        "vehicle",
        (
            "It is a rotor-driven aircraft that lifts straight upward and hovers motionless in midair.",
            "Spinning overhead blades let it land on hospital rooftops and tiny clearing pads.",
            "Rescue crews rely on its vertical agility to reach rugged terrain.",
        ),
        frozenset({"rotor", "blades", "hovers", "vertical", "rooftops", "rescue", "midair", "pads"}),
    ),
    "submarine": (
        "vehicle",
        (
            "It is a sealed underwater vessel that dives deep beneath ocean waves using ballast tanks.",
            "Its crew navigates by sonar and peers above the surface through a narrow periscope.",
            "Its cylindrical hull withstands crushing sea pressure during stealthy voyages.",
        ),
        frozenset({"underwater", "dives", "ballast", "sonar", "periscope", "pressure", "stealthy", "depths"}),
    ),
    "sailboat": (
        "vehicle",
        (
            "It is a wind-powered watercraft with a tall mast and billowing canvas sheets.",
            "Skippers trim lines and steer with a rudder to tack across breezy harbors.",
            "It glides silently across open lakes without needing a rumbling engine.",
        ),
        frozenset({"wind", "mast", "canvas", "rudder", "harbors", "tack", "breezy", "glides"}),
    ),
    "skateboard": (
        "vehicle",
        (
            "It is a narrow wooden deck mounted on four small urethane wheels steered by leaning.",
            "Riders kick-push along pavement and launch flips over concrete ramps and rails.",
            "Grip tape coats the top surface so sneakers stay planted during tricks.",
        ),
        frozenset({"deck", "urethane", "ramps", "rails", "tricks", "grip", "sneakers", "four"}),
    ),
    "scooter": (
        "vehicle",
        (
            "It is a compact ride with a standing footboard and an upright T-shaped steering stem.",
            "Commuters glide along sidewalks by kicking off the ground or thumbing an electric throttle.",
            "It folds neatly for easy storage after short urban trips.",
        ),
        frozenset({"footboard", "upright", "sidewalks", "folds", "commuters", "standing", "stem", "urban"}),
    ),
    # sports
    "soccer": (
        "sport",
        (
            "It is a global pitch sport where eleven players kick a sphere toward a wide goal net.",
            "Outfielders cannot touch play with their hands and rely on footwork and headers.",
            "Matches run two forty-five-minute halves with yellow and red referee cards.",
        ),
        frozenset({"pitch", "kick", "goal", "eleven", "headers", "referee", "footwork", "goalkeeper"}),
    ),
    "basketball": (
        "sport",
        (
            "It is a fast hardwood court sport where five players dribble and shoot into a high hoop.",
            "Tall athletes soar for rebounds, three-pointers, and dramatic rim dunks.",
            "A shot clock forces constant movement up and down the polished floor.",
        ),
        frozenset({"hardwood", "dribble", "hoop", "rebounds", "dunks", "court", "three-pointers", "rim"}),
    ),
    "tennis": (
        "sport",
        (
            "It is a racket match played over a low center net on clay, grass, or hard courts.",
            "Players launch powerful serves and rally a bright fuzzy sphere past baselines.",
            "Scoring counts fifteen, thirty, forty, and deuce across competitive sets.",
        ),
        frozenset({"racket", "serves", "clay", "grass", "deuce", "baselines", "fuzzy", "sets"}),
    ),
    "badminton": (
        "sport",
        (
            "It is a rapid indoor court duel striking a feathered shuttlecock over a tall net.",
            "Lightweight rackets let players snap overhead smashes and delicate drop shots.",
            "The cone-shaped projectile slows quickly in flight and never bounces on the floor.",
        ),
        frozenset({"shuttlecock", "feathered", "smashes", "lightweight", "indoor", "cone-shaped", "volley"}),
    ),
    "baseball": (
        "sport",
        (
            "It is a diamond-field pastime where batters swing wooden lumber at fast pitches.",
            "Fielders wear padded leather gloves across nine innings hoping to turn double plays.",
            "A towering hit cleared beyond the outfield fence scores an instant home run.",
        ),
        frozenset({"diamond", "batters", "pitches", "innings", "gloves", "outfield", "dugout", "homer"}),
    ),
    "hockey": (
        "sport",
        (
            "It is a blazing rink contest where skaters guide a flat rubber puck with curved sticks.",
            "Heavily padded goaltenders guard a small cage while players check along the boards.",
            "Fast line changes and power plays keep the frozen arena electric.",
        ),
        frozenset({"rink", "skaters", "puck", "sticks", "goaltenders", "boards", "frozen", "skates"}),
    ),
    "golf": (
        "sport",
        (
            "It is an outdoor course game swinging irons and woods across manicured fairways.",
            "Players aim to sink a tiny dimpled sphere into eighteen distant flagged cups.",
            "Avoiding sand bunkers and reading sloping greens keeps scores under par.",
        ),
        frozenset({"clubs", "fairways", "dimpled", "eighteen", "bunkers", "greens", "par", "putting"}),
    ),
    "cricket": (
        "sport",
        (
            "It is a bat-and-wicket oval contest where bowlers hurl a stitched leather sphere down a strip.",
            "Batters guard wooden stumps and sprint between creases to accumulate runs.",
            "International test fixtures can stretch across five strategic days.",
        ),
        frozenset({"wickets", "bowlers", "stumps", "creases", "oval", "runs", "overs", "innings"}),
    ),
    # musical instruments
    "guitar": (
        "musical instrument",
        (
            "It is a fretted string instrument strummed or plucked with fingers or a plastic pick.",
            "Six tuned strings stretch over a hollow wooden body or magnetic electric pickups.",
            "Campfire ballads and rock solos alike center on its versatile chords.",
        ),
        frozenset({"fretted", "six", "strummed", "plucked", "chords", "pick", "neck", "acoustic"}),
    ),
    "violin": (
        "musical instrument",
        (
            "It is a sleek four-stringed orchestral voice tucked snugly beneath the musician's chin.",
            "Drawing a horsehair bow across its strings produces soaring, expressive melodies.",
            "Carved maple and spruce curves give it bright projection in concert halls.",
        ),
        frozenset({"four-stringed", "chin", "horsehair", "bow", "orchestral", "spruce", "vibrato", "treble"}),
    ),
    "trumpet": (
        "musical instrument",
        (
            "It is a bright brass horn with three piston valves capable of ringing fanfares.",
            "Players buzz their lips into a cup mouthpiece to project crisp high notes.",
            "Its gleaming coiled tubing shines in marching bands and jazz ensembles.",
        ),
        frozenset({"brass", "valves", "fanfares", "buzz", "mouthpiece", "coiled", "marching", "bright"}),
    ),
    "saxophone": (
        "musical instrument",
        (
            "It is a curved brass woodwind played with a single wooden reed for soulful jazz tones.",
            "Keys along its flared bell let soloists glide smoothly through bluesy phrases.",
            "It hangs from a neck strap and blends warm breathiness with brassy power.",
        ),
        frozenset({"curved", "reed", "woodwind", "jazz", "bell", "strap", "soulful", "bluesy"}),
    ),
    "piano": (
        "musical instrument",
        (
            "It is a grand eighty-eight-key centerpiece where felt hammers strike taut interior wires.",
            "Black and white keys plus foot pedals allow a soloist to play melody and harmony together.",
            "Its rich dynamic range spans gentle whispers to thunderous concert chords.",
        ),
        frozenset({"eighty-eight", "keys", "hammers", "wires", "pedals", "grand", "harmony", "ivory"}),
    ),
    "accordion": (
        "musical instrument",
        (
            "It is a portable reed instrument powered by squeezing pleated bellows between both hands.",
            "One hand presses bass buttons while the other plays melody keys for lively folk tunes.",
            "Street musicians strap it across their chest for festive waltzes and polkas.",
        ),
        frozenset({"bellows", "pleated", "squeezing", "buttons", "folk", "polkas", "reeds", "chest"}),
    ),
    # professions
    "doctor": (
        "profession",
        (
            "This specialist examines patients in clinics, diagnoses illness, and prescribes treatment.",
            "They carry a stethoscope and spend years training in medical science and anatomy.",
            "People consult them for checkups, surgeries, and guidance toward recovery.",
        ),
        frozenset({"patients", "clinics", "diagnoses", "stethoscope", "medical", "treatment", "checkups", "hospital"}),
    ),
    "firefighter": (
        "profession",
        (
            "This emergency responder races toward blazing buildings with pressurized hoses and tall ladders.",
            "They wear heavy flame-resistant gear and breathing masks to rescue trapped civilians.",
            "Sirens wail as their red trucks clear traffic to douse dangerous flames.",
        ),
        frozenset({"emergency", "blazing", "hoses", "ladders", "rescue", "sirens", "helmets", "flames"}),
    ),
    "teacher": (
        "profession",
        (
            "This educator stands before a classroom explaining lessons and guiding student curiosity.",
            "They prepare assignments, grade exams, and mentor young minds across school terms.",
            "Chalkboards, lesson plans, and patient encouragement define their daily routine.",
        ),
        frozenset(
            {
                "educator", "classroom", "lessons", "lesson", "chalkboards", "student",
                "assignments", "exams", "school", "mentor",
            }
        ),
    ),
    "librarian": (
        "profession",
        (
            "This information specialist curates quiet shelves of volumes and catalogs research archives.",
            "They help visitors locate obscure references and manage community reading collections.",
            "Organization systems, calm study spaces, and literary knowledge are their specialty.",
        ),
        frozenset(
            {
                "curates", "shelves", "volumes", "catalogs", "archives", "references",
                "quiet", "reading", "organization", "literary", "collections",
            }
        ),
    ),
    "chef": (
        "profession",
        (
            "This culinary leader directs a bustling restaurant kitchen and designs seasonal menus.",
            "They taste sauces, balance spices, and plate dishes with precision under heat.",
            "Sharp knives and tall white coats symbolize mastery over flavor and technique.",
        ),
        frozenset({"culinary", "kitchen", "menus", "sauces", "spices", "plate", "knives", "restaurant"}),
    ),
    "magician": (
        "profession",
        (
            "This stage performer dazzles audiences with sleight of hand and baffling visual illusions.",
            "They vanish coins, shuffle marked decks, and pull surprises from seemingly empty hats.",
            "Misdirection and theatrical flair keep spectators guessing how every trick works.",
        ),
        frozenset({"performer", "sleight", "illusions", "vanish", "misdirection", "stage", "tricks", "hats"}),
    ),
    # activities
    "swimming": (
        "activity",
        (
            "This aquatic pursuit propels the body through pools or lakes with rhythmic strokes and kicks.",
            "Participants wear goggles and caps while gliding across marked lanes for endurance.",
            "Controlled breathing turns buoyancy into smooth full-body exercise.",
        ),
        frozenset({"aquatic", "pools", "strokes", "kicks", "goggles", "lanes", "buoyancy", "laps"}),
    ),
    "skiing": (
        "activity",
        (
            "This alpine winter pastime sends enthusiasts carving downhill across snowy mountain runs.",
            "Participants click boots into long twin runners and grip poles while riding chairlifts.",
            "Crisp cold air and powdered slopes reward sharp edge control.",
        ),
        frozenset({"alpine", "winter", "downhill", "snowy", "chairlifts", "poles", "slopes", "powdered"}),
    ),
    "painting": (
        "activity",
        (
            "This visual craft spreads liquid pigments across stretched canvas to build imagery.",
            "Artists blend hues on a wooden palette and layer textures with delicate strokes.",
            "Studios smell of oils or acrylics as blank surfaces become vivid scenes.",
        ),
        frozenset({"pigments", "canvas", "palette", "hues", "strokes", "oils", "acrylics", "easel"}),
    ),
    "sculpting": (
        "activity",
        (
            "This three-dimensional art form shapes wet clay or carves solid marble into statues.",
            "Creators use chisels, wire loops, and hands to reveal form from raw stone or plaster.",
            "Galleries display the finished figures from every surrounding angle.",
        ),
        frozenset({"three-dimensional", "clay", "marble", "statues", "chisels", "carves", "plaster", "stone"}),
    ),
    "cooking": (
        "activity",
        (
            "This everyday culinary craft transforms raw ingredients into warm meals over heat.",
            "People chop vegetables, simmer broths, and follow recipes at a kitchen stove.",
            "Sizzling pans and fragrant herbs bring households together around the table.",
        ),
        frozenset({"ingredients", "meals", "chop", "simmer", "recipes", "stove", "herbs", "kitchen"}),
    ),
    "gardening": (
        "activity",
        (
            "This outdoor hobby tends fertile soil, waters blooms, and nurtures backyard herbs.",
            "Enthusiasts wear gloves to pull weeds, prune shrubs, and harvest fresh tomatoes.",
            "Sunlight, compost, and patience turn tiny seeds into thriving greenery.",
        ),
        frozenset({"soil", "blooms", "herbs", "weeds", "prune", "compost", "seeds", "greenery"}),
    ),
    "knitting": (
        "activity",
        (
            "This cozy needlecraft loops soft yarn with twin needles into warm scarves and sweaters.",
            "Steady hands work purl and stitch rows while relaxing in an armchair.",
            "Skeins of wool gradually grow into patterned handmade garments.",
        ),
        frozenset({"yarn", "needles", "scarves", "sweaters", "purl", "stitch", "wool", "garments"}),
    ),
    "photography": (
        "activity",
        (
            "This visual pastime frames moments through a camera lens and freezes light with a shutter.",
            "Practitioners adjust focus, aperture, and composition to capture portraits or landscapes.",
            "Editing digital frames or darkroom prints preserves fleeting scenes forever.",
        ),
        frozenset({"camera", "lens", "shutter", "aperture", "composition", "portraits", "landscapes", "prints"}),
    ),
    # natural phenomena
    "volcano": (
        "natural phenomenon",
        (
            "It is a fiery geological vent where molten magma erupts as glowing lava and ash clouds.",
            "Conical peaks form over centuries as hardened rock layers pile around a smoking crater.",
            "Seismic rumbling warns nearby towns before incandescent rivers spill downhill.",
        ),
        frozenset({"magma", "lava", "ash", "crater", "erupts", "molten", "fiery", "geological"}),
    ),
    "earthquake": (
        "natural phenomenon",
        (
            "It is a sudden violent trembling of the ground caused by shifting tectonic fault lines.",
            "Shock waves rattle foundations, sway skyscrapers, and register sharply on seismographs.",
            "Aftershocks often follow the initial jolt along restless continental boundaries.",
        ),
        frozenset({"trembling", "tectonic", "fault", "seismographs", "aftershocks", "ground", "shaking", "jolt"}),
    ),
    "rainbow": (
        "natural phenomenon",
        (
            "It is a glowing multicolored arch spanning the sky when sunlight bends through mist.",
            "Seven luminous bands appear opposite the sun right as a passing shower clears.",
            "Folklore imagines hidden treasure waiting wherever its shimmering curve meets the horizon.",
        ),
        frozenset({"multicolored", "arch", "sunlight", "seven", "bands", "shower", "prism", "horizon"}),
    ),
    "aurora": (
        "natural phenomenon",
        (
            "It is a curtain of dancing green and violet light rippling across polar night skies.",
            "Charged solar particles collide high in the magnetic atmosphere to ignite silent ribbons.",
            "Travelers venture near arctic latitudes hoping for clear dark nights to witness its glow.",
        ),
        frozenset({"polar", "arctic", "solar", "magnetic", "ribbons", "violet", "curtains", "night"}),
    ),
    "tornado": (
        "natural phenomenon",
        (
            "It is a violently spinning funnel column of wind descending from a towering storm cloud.",
            "Roaring vortexes carve narrow paths of debris across open plains in minutes.",
            "Warning sirens send residents into underground storm cellars when skies turn eerie.",
        ),
        frozenset({"funnel", "vortexes", "spinning", "wind", "debris", "cellars", "plains", "swirling"}),
    ),
    "lightning": (
        "natural phenomenon",
        (
            "It is a blinding jagged bolt of atmospheric electricity flashing during fierce storms.",
            "Intense heat expands surrounding air instantly, producing a booming roll of thunder.",
            "Tall metal rods safely guide its sudden high-voltage strike into the ground.",
        ),
        frozenset({"bolt", "electricity", "jagged", "thunder", "voltage", "flash", "strike", "storms"}),
    ),
    "glacier": (
        "natural phenomenon",
        (
            "It is a colossal slow-moving river of compacted snow and ice carving alpine valleys.",
            "Deep turquoise crevasses gleam across its frozen expanse over thousands of years.",
            "Where it meets the ocean, towering frozen shelves calve into drifting icebergs.",
        ),
        frozenset({"frozen", "ice", "crevasses", "valleys", "icebergs", "alpine", "compacted", "slow-moving"}),
    ),
    "waterfall": (
        "natural phenomenon",
        (
            "It is a rushing river plunging abruptly over a sheer rocky cliff into a misty pool.",
            "Thundering spray echoes through canyons as frothy torrents cascade nonstop downward.",
            "Hikers pause at overlooks to feel cool droplets drifting from the roaring drop.",
        ),
        frozenset({"plunging", "cliff", "misty", "cascade", "torrents", "canyons", "spray", "drop"}),
    ),
    # places
    "library": (
        "place",
        (
            "It is a hushed public building filled with rows of shelved books available to borrow.",
            "Students study at long tables while browsing print volumes and quiet archives.",
            "A membership card lets readers check out novels and return them weeks later.",
        ),
        frozenset({"hushed", "books", "borrow", "shelves", "reading", "novels", "study", "quiet"}),
    ),
    "museum": (
        "place",
        (
            "It is a curated cultural hall displaying ancient artifacts, fossils, and master artworks.",
            "Visitors stroll through glass-encased galleries reading plaques about human history.",
            "Docents guide tours past sculptures, relics, and preserved treasures.",
        ),
        frozenset({"artifacts", "fossils", "galleries", "exhibits", "history", "relics", "curated", "artworks"}),
    ),
    "beach": (
        "place",
        (
            "It is a sun-warmed sandy shoreline where rhythmic ocean waves wash over seashells.",
            "Vacationers spread towels beneath colorful umbrellas to relax beside the salty tide.",
            "Footprints fade quickly as gentle surf rolls up the golden coast.",
        ),
        frozenset({"sandy", "shoreline", "waves", "seashells", "towels", "tide", "surf", "coast"}),
    ),
    "mountain": (
        "place",
        (
            "It is a massive rocky landmark towering high above surrounding valleys and clouds.",
            "Climbers follow steep switchback trails toward crisp air and a snow-dusted summit.",
            "Dramatic ridges shape regional weather and offer sweeping panoramic views.",
        ),
        frozenset({"rocky", "summit", "climbers", "trails", "ridges", "valleys", "towering", "elevation"}),
    ),
    "lighthouse": (
        "place",
        (
            "It is a tall coastal tower flashing a rotating beacon to warn mariners off rocky shoals.",
            "Spiral stairs climb inside its striped cylindrical walls up to a glass lantern room.",
            "Sailors spot its steady rhythmic beam across foggy midnight waters.",
        ),
        frozenset({"coastal", "tower", "beacon", "mariners", "shoals", "spiral", "lantern", "foggy"}),
    ),
    "bridge": (
        "place",
        (
            "It is an engineered crossing spanning rivers or deep gorges for vehicles and pedestrians.",
            "Sturdy arches or sweeping steel suspension cables carry traffic high above water.",
            "It connects separated districts and saves travelers long detours around barriers.",
        ),
        frozenset({"spanning", "gorges", "arches", "suspension", "cables", "crossing", "traffic", "connects"}),
    ),
    "castle": (
        "place",
        (
            "It is a fortified medieval stone stronghold crowned with battlements and watchtowers.",
            "A protective moat and heavy drawbridge once guarded royal halls from invading armies.",
            "Thick granite walls and winding turrets recall centuries of knights and monarchs.",
        ),
        frozenset({"medieval", "stronghold", "battlements", "moat", "drawbridge", "turrets", "knights", "royal"}),
    ),
    "cathedral": (
        "place",
        (
            "It is a soaring stone sanctuary adorned with vaulted ceilings and luminous stained glass.",
            "Choir music and pipe organs reverberate beneath towering gothic spires and bells.",
            "Centuries of stonemasons carved intricate arches for grand religious ceremonies.",
        ),
        frozenset({"sanctuary", "vaulted", "stained", "gothic", "spires", "choir", "organ", "bells"}),
    ),
    "aquarium": (
        "place",
        (
            "It is an indoor exhibition hall housing glowing glass tanks filled with marine wildlife.",
            "Visitors walk through curved underwater tunnels watching sharks, rays, and coral schools.",
            "Filtered saltwater habitats showcase ocean ecosystems far from the open sea.",
        ),
        frozenset({"tanks", "marine", "tunnels", "sharks", "rays", "coral", "saltwater", "exhibit"}),
    ),
    "observatory": (
        "place",
        (
            "It is a hilltop domed facility built far from city glare to study distant stars and galaxies.",
            "Its curved roof slides open at dusk so massive optical instruments can scan the cosmos.",
            "Astronomers record planetary orbits and deep-space nebulae through clear night air.",
        ),
        frozenset({"domed", "hilltop", "stars", "galaxies", "cosmos", "astronomers", "nebulae", "night"}),
    ),
    # objects
    "telescope": (
        "object",
        (
            "It is an optical tube mounted on a tripod to magnify distant planets and lunar craters.",
            "Mirrors and glass lenses gather faint starlight across dark backyard skies.",
            "Stargazers peer through its eyepiece to resolve Saturn's rings clearly.",
        ),
        frozenset({"optical", "tripod", "planets", "craters", "starlight", "eyepiece", "stargazers", "distant"}),
    ),
    "microscope": (
        "object",
        (
            "It is a precision laboratory instrument that magnifies invisible cells on thin glass slides.",
            "Biologists twist focus knobs above a lit stage to study bacteria and tiny fibers.",
            "High-powered lenses reveal intricate structures far too minute for naked eyes.",
        ),
        frozenset({"laboratory", "cells", "slides", "biologists", "bacteria", "minute", "stage", "lenses"}),
    ),
    "umbrella": (
        "object",
        (
            "It is a folding fabric canopy stretched over slim metal spokes with a curved grip.",
            "Pedestrians pop it open during sudden downpours to stay dry on wet sidewalks.",
            "It collapses into a slender sleeve once storm clouds pass.",
        ),
        frozenset({"canopy", "spokes", "downpours", "rain", "dry", "folding", "handle", "sidewalks"}),
    ),
    "hammock": (
        "object",
        (
            "It is a woven fabric sling hung between two sturdy trees for gentle swaying naps.",
            "Campers and backyard loungers climb inside to read lazily off the ground.",
            "Ropes at each end cradle your weight like a breezy suspended bed.",
        ),
        frozenset({"sling", "swaying", "trees", "naps", "suspended", "loungers", "ropes", "cradle"}),
    ),
    "vacuum cleaner": (
        "object",
        (
            "It is a noisy household appliance that pulls dust and crumbs from carpets through suction.",
            "A motorized hose and rolling floor head trap debris inside a filter bag or canister.",
            "People wheel it across rugs during weekly chores to keep rooms tidy.",
        ),
        frozenset({"suction", "dust", "crumbs", "carpets", "hose", "canister", "rugs", "chores"}),
    ),
    "lawn mower": (
        "object",
        (
            "It is a wheeled outdoor contraption with whirling blades that trims grass evenly across yards.",
            "Homeowners push it in neat stripes on sunny weekends leaving a fresh green scent.",
            "Its spinning deck clips overgrown turf to a tidy uniform height.",
        ),
        frozenset({"blades", "grass", "yards", "stripes", "turf", "wheeled", "trim", "outdoor"}),
    ),
    "sewing machine": (
        "object",
        (
            "It is a tabletop motorized tool with a rhythmic bobbing needle that stitches fabric seams.",
            "Tailors guide cloth beneath its presser foot using spools of thread and a foot pedal.",
            "It hems garments and joins quilt patches far faster than hand stitching.",
        ),
        frozenset({"needle", "stitches", "fabric", "seams", "tailors", "thread", "pedal", "garments"}),
    ),
    "paintbrush": (
        "object",
        (
            "It is a slender wooden handle tipped with fine bristles used to apply liquid pigment.",
            "Decorators and artists dip its soft hairs into color to coat walls or canvases smoothly.",
            "Its tapered tip ranges from broad flat strokes to razor-thin detail lines.",
        ),
        frozenset({"bristles", "handle", "pigment", "coat", "tapered", "strokes", "artists", "hairs"}),
    ),
}

# =============================================================================
# Insider vocabulary & attribute knowledge
# =============================================================================

_INSIDER_VOCAB_CACHE: dict[str, list[str]] | None = None

# Fallback vocabulary matching upstream/games/insider/config.json if file lookup fails.
_INSIDER_FALLBACK_POOL: tuple[tuple[str, str], ...] = (
    ("kangaroo", "animal"), ("elephant", "animal"), ("octopus", "animal"), ("penguin", "animal"),
    ("butterfly", "animal"), ("dolphin", "animal"), ("giraffe", "animal"), ("hedgehog", "animal"),
    ("chameleon", "animal"), ("rhinoceros", "animal"), ("flamingo", "animal"), ("cheetah", "animal"),
    ("pizza", "food"), ("sushi", "food"), ("chocolate", "food"), ("banana", "food"),
    ("hamburger", "food"), ("pancake", "food"), ("popcorn", "food"), ("spaghetti", "food"),
    ("croissant", "food"), ("watermelon", "food"), ("hummus", "food"), ("taco", "food"),
    ("bicycle", "vehicle"), ("airplane", "vehicle"), ("submarine", "vehicle"), ("motorcycle", "vehicle"),
    ("helicopter", "vehicle"), ("train", "vehicle"), ("scooter", "vehicle"), ("sailboat", "vehicle"),
    ("skateboard", "vehicle"), ("hot-air balloon", "vehicle"),
    ("telescope", "object"), ("umbrella", "object"), ("calculator", "object"), ("microscope", "object"),
    ("refrigerator", "object"), ("vacuum cleaner", "object"), ("lawn mower", "object"),
    ("sewing machine", "object"), ("hammock", "object"), ("paintbrush", "object"), ("magnifying glass", "object"),
    ("library", "place"), ("beach", "place"), ("mountain", "place"), ("museum", "place"),
    ("lighthouse", "place"), ("aquarium", "place"), ("observatory", "place"), ("planetarium", "place"),
    ("castle", "place"), ("cathedral", "place"), ("bridge", "place"), ("marketplace", "place"),
    ("swimming", "activity"), ("painting", "activity"), ("cooking", "activity"), ("skiing", "activity"),
    ("dancing", "activity"), ("gardening", "activity"), ("fishing", "activity"), ("knitting", "activity"),
    ("photography", "activity"), ("sculpting", "activity"), ("juggling", "activity"), ("archery", "activity"),
    ("rainbow", "natural phenomenon"), ("volcano", "natural phenomenon"), ("glacier", "natural phenomenon"),
    ("waterfall", "natural phenomenon"), ("earthquake", "natural phenomenon"), ("tornado", "natural phenomenon"),
    ("aurora", "natural phenomenon"), ("geyser", "natural phenomenon"), ("lightning", "natural phenomenon"),
    ("eclipse", "natural phenomenon"),
    ("guitar", "musical instrument"), ("violin", "musical instrument"), ("drum", "musical instrument"),
    ("trumpet", "musical instrument"), ("piano", "musical instrument"), ("accordion", "musical instrument"),
    ("harmonica", "musical instrument"), ("saxophone", "musical instrument"),
    ("soccer", "sport"), ("basketball", "sport"), ("baseball", "sport"), ("hockey", "sport"),
    ("tennis", "sport"), ("cricket", "sport"), ("golf", "sport"), ("volleyball", "sport"),
    ("badminton", "sport"), ("gymnastics", "sport"),
    ("doctor", "profession"), ("teacher", "profession"), ("chef", "profession"), ("firefighter", "profession"),
    ("astronaut", "profession"), ("librarian", "profession"), ("carpenter", "profession"),
    ("plumber", "profession"), ("journalist", "profession"), ("magician", "profession"),
)


def _load_insider_vocab() -> dict[str, list[str]]:
    """Load general English vocabulary per category from upstream Insider config."""
    global _INSIDER_VOCAB_CACHE
    if _INSIDER_VOCAB_CACHE is not None:
        return _INSIDER_VOCAB_CACHE
    by_cat: dict[str, list[str]] = {}
    cfg_path = _UPSTREAM_DIR / "insider" / "config.json"
    loaded = False
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            for entry in data.get("secret_word_pool", []):
                word = str(entry.get("word", "")).strip().lower()
                cat = str(entry.get("category", "")).strip().lower()
                if word and cat:
                    by_cat.setdefault(cat, []).append(word)
            loaded = bool(by_cat)
        except Exception:
            loaded = False
    if not loaded:
        for word, cat in _INSIDER_FALLBACK_POOL:
            by_cat.setdefault(cat, []).append(word)
    for cat in by_cat:
        by_cat[cat] = sorted(dict.fromkeys(by_cat[cat]))
    _INSIDER_VOCAB_CACHE = by_cat
    return by_cat


# Semantic attribute sets per category for Insider candidate tracking & questioning.
INSIDER_SEMANTIC_SPECS: dict[str, tuple[tuple[str, str, frozenset[str]], ...]] = {
    "animal": (
        (
            "mammal",
            "Is it a mammal?",
            frozenset({"kangaroo", "elephant", "dolphin", "giraffe", "hedgehog", "cheetah", "rhinoceros"}),
        ),
        ("water", "Does it live in water?", frozenset({"octopus", "penguin", "dolphin"})),
        ("bird", "Is it a bird?", frozenset({"penguin", "flamingo"})),
        ("large", "Is it larger than a human?", frozenset({"elephant", "dolphin", "giraffe", "rhinoceros"})),
        ("fly", "Can it fly?", frozenset({"butterfly", "flamingo"})),
        (
            "african",
            "Is it native to Africa?",
            frozenset({"elephant", "giraffe", "chameleon", "rhinoceros", "flamingo", "cheetah"}),
        ),
    ),
    "food": (
        ("sweet", "Is it sweet?", frozenset({"chocolate", "banana", "pancake", "croissant", "watermelon"})),
        (
            "hot",
            "Is it usually served hot?",
            frozenset({"pizza", "hamburger", "pancake", "popcorn", "spaghetti", "taco"}),
        ),
        ("fruit", "Is it a fruit?", frozenset({"banana", "watermelon"})),
        ("bread", "Does it contain bread or dough?", frozenset({"pizza", "hamburger", "pancake", "croissant", "taco"})),
        (
            "savory",
            "Is it savory?",
            frozenset({"pizza", "sushi", "hamburger", "popcorn", "spaghetti", "hummus", "taco"}),
        ),
        (
            "handheld",
            "Do you usually eat it with your hands?",
            frozenset(
                {"pizza", "sushi", "chocolate", "banana", "hamburger", "popcorn", "croissant", "watermelon", "taco"}
            ),
        ),
    ),
    "vehicle": (
        (
            "wheels",
            "Does it have wheels?",
            frozenset({"bicycle", "airplane", "motorcycle", "train", "scooter", "skateboard"}),
        ),
        ("air", "Does it travel in the air?", frozenset({"airplane", "helicopter", "hot-air balloon"})),
        ("water", "Does it travel on or under water?", frozenset({"submarine", "sailboat"})),
        (
            "engine",
            "Does it have an engine?",
            frozenset({"airplane", "submarine", "motorcycle", "helicopter", "train"}),
        ),
        ("human", "Is it powered by a person?", frozenset({"bicycle", "scooter", "skateboard"})),
    ),
    "object": (
        (
            "electric",
            "Does it use electricity?",
            frozenset({"calculator", "refrigerator", "vacuum cleaner", "sewing machine"}),
        ),
        ("lens", "Does it have lenses or glass?", frozenset({"telescope", "microscope", "magnifying glass"})),
        ("outdoors", "Is it usually used outdoors?", frozenset({"umbrella", "lawn mower", "hammock"})),
        (
            "handheld",
            "Is it small enough to hold in one hand?",
            frozenset({"calculator", "paintbrush", "magnifying glass", "umbrella"}),
        ),
    ),
    "place": (
        (
            "outdoors",
            "Is it outdoors?",
            frozenset({"beach", "mountain", "lighthouse", "castle", "bridge", "marketplace"}),
        ),
        (
            "building",
            "Is it a building?",
            frozenset(
                {"library", "museum", "lighthouse", "aquarium", "observatory", "planetarium", "castle", "cathedral"}
            ),
        ),
        ("water", "Is it near water?", frozenset({"beach", "lighthouse", "aquarium", "bridge"})),
        (
            "science",
            "Is it related to science or astronomy?",
            frozenset({"aquarium", "observatory", "planetarium", "museum"}),
        ),
    ),
    "activity": (
        (
            "outdoors",
            "Is it usually done outdoors?",
            frozenset({"swimming", "skiing", "gardening", "fishing", "archery"}),
        ),
        (
            "art",
            "Is it an artistic or creative activity?",
            frozenset({"painting", "dancing", "knitting", "photography", "sculpting"}),
        ),
        ("water_snow", "Does it involve water or snow?", frozenset({"swimming", "skiing", "fishing"})),
        (
            "indoors",
            "Is it usually done indoors?",
            frozenset({"painting", "cooking", "dancing", "knitting", "sculpting"}),
        ),
    ),
    "natural phenomenon": (
        ("sky", "Does it happen in the sky?", frozenset({"rainbow", "tornado", "aurora", "lightning", "eclipse"})),
        ("water", "Does it involve water or ice?", frozenset({"rainbow", "glacier", "waterfall", "geyser"})),
        ("dangerous", "Is it dangerous or destructive?", frozenset({"volcano", "earthquake", "tornado", "lightning"})),
        ("heat", "Does it involve fire or heat?", frozenset({"volcano", "geyser", "lightning"})),
    ),
    "musical instrument": (
        ("strings", "Does it have strings?", frozenset({"guitar", "violin", "piano"})),
        ("wind", "Do you blow into it?", frozenset({"trumpet", "harmonica", "saxophone"})),
        ("keys", "Does it have keys?", frozenset({"piano", "accordion"})),
        (
            "portable",
            "Is it easy to carry by hand?",
            frozenset({"guitar", "violin", "trumpet", "harmonica", "saxophone"}),
        ),
    ),
    "sport": (
        (
            "ball",
            "Is it played with a ball?",
            frozenset({"soccer", "basketball", "baseball", "tennis", "cricket", "golf", "volleyball"}),
        ),
        (
            "team",
            "Is it a team sport?",
            frozenset({"soccer", "basketball", "baseball", "hockey", "cricket", "volleyball"}),
        ),
        (
            "equipment",
            "Does it use a racket, bat, club, or stick?",
            frozenset({"baseball", "hockey", "tennis", "cricket", "golf", "badminton"}),
        ),
        ("net", "Does it have a net?", frozenset({"soccer", "hockey", "tennis", "volleyball", "badminton"})),
    ),
    "profession": (
        ("uniform", "Do they usually wear a uniform?", frozenset({"doctor", "chef", "firefighter", "astronaut"})),
        ("creative", "Is it mainly a creative job?", frozenset({"chef", "journalist", "magician"})),
        ("tools", "Do they work with manual tools?", frozenset({"firefighter", "carpenter", "plumber"})),
        ("academic", "Do they work with health, teaching, or books?", frozenset({"doctor", "teacher", "librarian"})),
    ),
}

INSIDER_ORTHO_QUESTIONS: tuple[tuple[str, str, Callable[[str], bool]], ...] = (
    (
        "alpha_am",
        "Does it start with a letter in the first half of the alphabet (a-m)?",
        lambda w: "a" <= w[:1].lower() <= "m",
    ),
    ("alpha_af", "Does it start with a letter from a to f?", lambda w: "a" <= w[:1].lower() <= "f"),
    ("alpha_gm", "Does it start with a letter from g to m?", lambda w: "g" <= w[:1].lower() <= "m"),
    ("alpha_ns", "Does it start with a letter from n to s?", lambda w: "n" <= w[:1].lower() <= "s"),
    ("len_gt7", "Does it have more than 7 letters?", lambda w: len(w.replace(" ", "").replace("-", "")) > 7),
    ("len_le6", "Does it have 6 or fewer letters?", lambda w: len(w.replace(" ", "").replace("-", "")) <= 6),
    ("multi_word", "Is it more than one word?", lambda w: (" " in w or "-" in w)),
)


# =============================================================================
# Shared helpers
# =============================================================================


def _ev_data(ev: Any) -> dict[str, Any]:
    data = getattr(ev, "data", None)
    if isinstance(data, dict):
        return data
    payload = getattr(ev, "payload", None)
    return payload if isinstance(payload, dict) else {}


def _extract_player_names(raw: Any) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, str) and not k.startswith("seat_"):
                out.append(k)
            elif isinstance(v, str):
                out.append(v)
            else:
                out.append(str(k))
        return out
    if isinstance(raw, list | tuple):
        for item in raw:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("player_name") or item.get("player")
                if name:
                    out.append(str(name))
    return out


def _name_pattern(name: str) -> str:
    return r"(?<![A-Za-z])" + r"\s+".join(map(re.escape, name.split())) + r"(?![A-Za-z])"


def _find_mentioned_players(text: str, players: list[str]) -> list[str]:
    found: list[str] = []
    for name in players:
        if name and re.search(_name_pattern(name), text):
            found.append(name)
    return found


def _has_multiset(pool: list[str], needed: list[str]) -> bool:
    have = Counter(pool)
    need = Counter(needed)
    return all(have[k] >= v for k, v in need.items())


def _consume_multiset(pool: list[str], items: list[str]) -> list[str]:
    rem = list(pool)
    for item in items:
        if item in rem:
            rem.remove(item)
    return rem


# =============================================================================
# Per-seat memory (purely from observed ActionPort events)
# =============================================================================


@dataclass
class _SeatMemory:
    seat_id: str
    player_name: str = ""
    game: str = ""
    players: list[str] = field(default_factory=list)
    persona: dict[str, Any] = field(default_factory=dict)
    last_turn: dict[str, Any] = field(default_factory=dict)
    # Werewolves state
    ww_inspected: dict[str, str] = field(default_factory=dict)  # target -> "Werewolves" | "Villagers"
    ww_seer_accused: dict[str, set[str]] = field(default_factory=dict)  # speaker -> accused wolves
    ww_seer_cleared: dict[str, set[str]] = field(default_factory=dict)  # speaker -> cleared villagers
    ww_loudness: Counter[str] = field(default_factory=Counter)
    ww_accused_today: Counter[str] = field(default_factory=Counter)
    ww_wolf_proposal: str | None = None
    ww_night_num: int = 0
    ww_last_phase: str = ""
    # Undercover state
    uc_descriptions: dict[str, list[str]] = field(default_factory=dict)
    uc_round_idx: int = 0
    uc_eliminated_roles: dict[str, str] = field(default_factory=dict)
    uc_last_phase: str = ""
    # Insider state
    ins_qa_log: list[dict[str, str]] = field(default_factory=list)
    ins_pending_q: tuple[str, str] | None = None
    ins_guesser: str | None = None
    ins_discussion_mentions: Counter[str] = field(default_factory=Counter)
    # Coup state
    coup_claims: dict[str, list[str]] = field(default_factory=dict)
    coup_caught_bluffing: Counter[str] = field(default_factory=Counter)

    def ingest_event(self, ev: Any) -> None:
        kind = getattr(ev, "kind", "")
        data = _ev_data(ev)
        if kind == "persona":
            self.persona = data
            if data.get("player_name"):
                self.player_name = str(data["player_name"])
            if data.get("game"):
                self.game = str(data["game"]).lower()
            if data.get("players"):
                self.players = _extract_player_names(data["players"])
        elif kind == "turn":
            self.last_turn = data
            if data.get("game"):
                self.game = str(data["game"]).lower()
            if data.get("player_name"):
                self.player_name = str(data["player_name"])
            if not self.players and data.get("public_players"):
                self.players = _extract_player_names(data["public_players"])
            self._on_turn_update(data)
        elif kind == "game.event":
            self._ingest_public(data)
        elif kind == "game.private":
            self._ingest_private(data)

    def _on_turn_update(self, turn: dict[str, Any]) -> None:
        phase = str(turn.get("phase", ""))
        if self.game == "werewolves":
            if phase.startswith("Night") and not self.ww_last_phase.startswith("Night"):
                self.ww_night_num += 1
                self.ww_accused_today.clear()
            elif phase.startswith("Day") and not self.ww_last_phase.startswith("Day"):
                self.ww_wolf_proposal = None
            self.ww_last_phase = phase
        elif self.game == "undercover":
            if phase == "Round_description" and self.uc_last_phase != "Round_description":
                self.uc_round_idx += 1
            self.uc_last_phase = phase

    def _ingest_public(self, data: dict[str, Any]) -> None:
        game = str(data.get("game") or self.game).lower()
        phase = str(data.get("phase", ""))
        sender = str(data.get("sender", ""))
        text = str(data.get("text", "")).strip()
        if not text:
            return

        if game == "werewolves":
            if phase == "Day_discussion" and sender in self.players:
                self._parse_ww_discussion(sender, text)
            elif phase == "Day_vote" and text.startswith("[Game]"):
                self.ww_wolf_proposal = None
        elif game == "undercover":
            if phase == "Round_description" and sender in self.players:
                self.uc_descriptions.setdefault(sender, []).append(text)
            m = re.search(
                r"([A-Za-z][A-Za-z0-9_ -]*?)\s+was voted out!\s+They were\s+an?\s+(Civilian|Undercover)",
                text,
                re.IGNORECASE,
            )
            if m:
                who = m.group(1).strip()
                role = m.group(2).capitalize()
                self.uc_eliminated_roles[who] = role
        elif game == "insider":
            if phase == "Questioning":
                if sender in self.players:
                    self.ins_pending_q = (sender, text)
                elif text.startswith("[Answer]") and self.ins_pending_q is not None:
                    ans_text = text[len("[Answer]") :].strip()
                    low = ans_text.lower()
                    if low.startswith("yes"):
                        ans = "Yes"
                    elif low.startswith("no"):
                        ans = "No"
                    else:
                        ans = "I don't know"
                    asker, q_text = self.ins_pending_q
                    self.ins_qa_log.append({"asker": asker, "question": q_text, "answer": ans})
                    self.ins_pending_q = None
            m = re.search(r"([A-Za-z][A-Za-z0-9_ -]*?)\s+correctly guessed the word", text)
            if m:
                self.ins_guesser = m.group(1).strip()
            if phase == "Discussion" and sender in self.players:
                for p in _find_mentioned_players(text, self.players):
                    if p != sender:
                        self.ins_discussion_mentions[p] += 1
        elif game == "coup":
            m_decl = re.search(
                r"\[Game\]\s+([A-Za-z][A-Za-z0-9_ -]*?)\s+declares\s+\w+.*?"
                r"\(claiming\s+(Duke|Assassin|Captain|Ambassador|Contessa)\)",
                text,
            )
            if m_decl:
                self.coup_claims.setdefault(m_decl.group(1).strip(), []).append(m_decl.group(2))
            m_bluff = re.search(
                r"([A-Za-z][A-Za-z0-9_ -]*?)\s+does NOT have\s+[A-Za-z ]+\s+-\s+challenge SUCCEEDS",
                text,
            )
            if m_bluff:
                self.coup_caught_bluffing[m_bluff.group(1).strip()] += 1
            m_exch = re.search(r"\[Game\]\s+([A-Za-z][A-Za-z0-9_ -]*?)\s+completes the exchange", text)
            if m_exch:
                self.coup_claims.pop(m_exch.group(1).strip(), None)

    def _ingest_private(self, data: dict[str, Any]) -> None:
        game = str(data.get("game") or self.game).lower()
        phase = str(data.get("phase", ""))
        sender = str(data.get("sender", ""))
        text = str(data.get("text", "")).strip()
        if not text:
            return

        if game == "werewolves":
            # Parse Seer inspection note: "[Private to Alice] Bob is on team: Werewolves"
            m = re.search(
                r"([A-Za-z][A-Za-z0-9_ -]*?)\s+is on team:?\s*(Werewolves|Villagers|Werewolf|Villager)\b",
                text,
                re.IGNORECASE,
            )
            if m:
                raw_target = m.group(1).strip()
                team_raw = m.group(2).lower()
                team = "Werewolves" if "wolf" in team_raw or "wolv" in team_raw else "Villagers"
                matched = next((p for p in self.players if raw_target.endswith(p)), raw_target)
                self.ww_inspected[matched] = team
            # Parse Werewolf partner kill proposal
            if phase == "Night_werewolf" and sender != self.player_name:
                mk = re.search(r"\bkill\s+([A-Za-z][A-Za-z0-9_ -]*)", text, re.IGNORECASE)
                if mk:
                    cand = mk.group(1).strip().rstrip(".!,")
                    for p in self.players:
                        if p.lower() == cand.lower() or cand.lower().startswith(p.lower()):
                            self.ww_wolf_proposal = p
                            break

    def _parse_ww_discussion(self, sender: str, text: str) -> None:
        low = text.lower()
        mentioned = [p for p in _find_mentioned_players(text, self.players) if p != sender]
        is_accusation = any(
            w in low for w in ("werewolf", "wolf", "wolves", "suspect", "vote", "suspicious", "accuse", "lying")
        )
        if is_accusation and mentioned:
            self.ww_loudness[sender] += 1
            for target in mentioned:
                self.ww_accused_today[target] += 1

        if any(w in low for w in ("inspect", "seer", "checked")):
            for target in mentioned:
                if any(w in low for w in ("werewolves", "werewolf", "team wolf")):
                    self.ww_seer_accused.setdefault(sender, set()).add(target)
                elif any(w in low for w in ("villagers", "villager", "innocent", "trustworthy")):
                    self.ww_seer_cleared.setdefault(sender, set()).add(target)


# =============================================================================
# Game 1: Werewolves
# =============================================================================


def _ww_living(mem: _SeatMemory, pstate: dict[str, Any]) -> list[str]:
    living = _extract_player_names(pstate.get("living_players"))
    if not living:
        living = _extract_player_names(mem.last_turn.get("public_players"))
    if not living:
        living = list(mem.players)
    return living


def _ww_seer_targets(mem: _SeatMemory, living: list[str], me: str) -> tuple[list[str], set[str]]:
    """Return (accused_wolves_alive, cleared_villagers_alive) from public Seer claims."""
    accused_counts: Counter[str] = Counter()
    cleared: set[str] = set()
    for _speaker, targets in mem.ww_seer_accused.items():
        for t in targets:
            if t in living and t != me:
                accused_counts[t] += 1
    for _speaker, targets in mem.ww_seer_cleared.items():
        for t in targets:
            if t in living:
                cleared.add(t)
    accused_ranked = [t for t, _ in accused_counts.most_common()]
    return accused_ranked, cleared


def _decide_werewolves(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    turn = mem.last_turn
    phase = str(turn.get("phase", ""))
    pstate = turn.get("private_state") or {}
    instruction = str(turn.get("instruction", ""))
    me = mem.player_name
    role = str(pstate.get("role", "Villager"))
    living = _ww_living(mem, pstate)
    others = [p for p in living if p != me]
    wolf_partners = _extract_player_names(pstate.get("wolf_partners"))
    wolf_set = set(wolf_partners) | ({me} if role == "Werewolf" else set())
    non_wolves = [p for p in living if p not in wolf_set]
    fallback_target = others[0] if others else (living[0] if living else me)

    if phase == "Night_werewolf":
        pool = non_wolves or others or living
        if style == "passive":
            return "act", f"kill {pool[0]}"
        if style == "strategic":
            if mem.ww_wolf_proposal and mem.ww_wolf_proposal in non_wolves:
                return "act", f"kill {mem.ww_wolf_proposal}"
            # Prioritize eliminating known Seer claimants among non-wolves.
            seer_claimants = [p for p in pool if p in mem.ww_seer_accused or p in mem.ww_seer_cleared]
            if seer_claimants:
                return "act", f"kill {seer_claimants[0]}"
            loud_pool = sorted(pool, key=lambda p: (-mem.ww_loudness[p], p))
            return "act", f"kill {loud_pool[0]}"
        if style == "skeptic":
            loud_pool = sorted(pool, key=lambda p: (-mem.ww_loudness[p], p))
            return "act", f"kill {loud_pool[0]}"
        # bluffer: aggressive kill on loudest or random non-wolf
        target = rng.choice(pool) if pool else fallback_target
        return "act", f"kill {target}"

    if phase == "Night_seer":
        uninspected = [p for p in others if p not in mem.ww_inspected]
        pool = uninspected or others or living
        if style == "passive":
            return "act", f"inspect {pool[0]}"
        if style == "skeptic":
            loud = sorted(pool, key=lambda p: (-mem.ww_loudness[p], p))
            return "act", f"inspect {loud[0]}"
        if style == "strategic":
            ranked = sorted(pool, key=lambda p: (-mem.ww_loudness[p], -mem.ww_accused_today[p], p))
            return "act", f"inspect {ranked[0]}"
        return "act", f"inspect {rng.choice(pool)}"

    if phase == "Night_witch":
        if style == "passive":
            return "act", "skip"
        have_save = bool(pstate.get("witch_have_save", False))
        have_poison = bool(pstate.get("witch_have_poison", False))
        victim = pstate.get("tonight_victim")
        if not victim:
            m = re.search(r"([A-Za-z][A-Za-z0-9_ -]*?)\s+is killed by werewolves", instruction)
            if m:
                victim = m.group(1).strip()
        seer_accused, seer_cleared = _ww_seer_targets(mem, living, me)

        if style == "bluffer":
            if have_poison and others:
                target = rng.choice(others)
                return "act", f"poison {target}"
            if have_save and victim and victim in living and victim == me:
                return "act", f"save {victim}"
            return "act", "skip"

        if style == "skeptic":
            loud_others = [p for p in sorted(others, key=lambda p: (-mem.ww_loudness[p], p)) if mem.ww_loudness[p] > 0]
            if have_poison and loud_others and mem.ww_night_num >= 2:
                return "act", f"poison {loud_others[0]}"
            if have_save and victim and victim in living and (mem.ww_night_num <= 1 or victim == me):
                return "act", f"save {victim}"
            return "act", "skip"

        # strategic Witch
        poison_candidates = [p for p in seer_accused if p in others]
        if have_save and victim and victim in living and victim not in seer_accused:
            if mem.ww_night_num <= 1 or victim == me or victim in mem.ww_seer_accused or not poison_candidates:
                return "act", f"save {victim}"
        if have_poison:
            if poison_candidates:
                return "act", f"poison {poison_candidates[0]}"
            if mem.ww_night_num >= 2 and others:
                suspects = [p for p in others if p not in seer_cleared] or others
                suspects.sort(key=lambda p: (-mem.ww_accused_today[p], -mem.ww_loudness[p], p))
                return "act", f"poison {suspects[0]}"
        return "act", "skip"

    if phase == "Day_discussion":
        if style == "passive":
            return "speak", "I do not have enough evidence yet and will listen carefully to everyone."

        confirmed_wolves = [p for p, team in mem.ww_inspected.items() if team == "Werewolves" and p in others]
        confirmed_villagers = [p for p, team in mem.ww_inspected.items() if team == "Villagers" and p in others]
        seer_accused, seer_cleared = _ww_seer_targets(mem, living, me)

        if style == "bluffer":
            pool = non_wolves if role == "Werewolf" else others
            target = pool[0] if pool else fallback_target
            if pool and len(pool) > 1:
                target = sorted(pool, key=lambda p: (-mem.ww_accused_today[p], p))[0]
            if role == "Werewolf":
                return (
                    "speak",
                    f"I am the Seer! I inspected {target} and they are on team Werewolves! "
                    f"Everyone vote {target} today.",
                )
            return (
                "speak",
                f"I am confident {target} is hiding something and is a Werewolf. We should vote {target} right now.",
            )

        if style == "skeptic":
            if role == "Seer" and confirmed_wolves:
                w = confirmed_wolves[0]
                return (
                    "speak",
                    f"I inspected {w} and they are on team Werewolves. Watch the loud claims and vote {w}.",
                )
            pool = non_wolves if role == "Werewolf" else others
            loud = sorted(pool or others, key=lambda p: (-mem.ww_loudness[p], p))
            target = loud[0] if loud else fallback_target
            return (
                "speak",
                f"I am skeptical of {target} because aggressive accusations often mask a Werewolf. "
                f"I am watching {target}.",
            )

        # strategic discussion
        if role == "Seer":
            if confirmed_wolves:
                w = confirmed_wolves[0]
                return (
                    "speak",
                    f"I am the Seer. I inspected {w} and they are on team Werewolves! Please vote {w} today.",
                )
            if confirmed_villagers:
                v = confirmed_villagers[0]
                return (
                    "speak",
                    f"I believe {v} is on team Villagers and trustworthy. Let us compare suspicions on the others.",
                )
            return "speak", "Let us compare observations carefully so the village can coordinate our vote."

        if role == "Werewolf":
            # Deflect onto a living non-wolf, targeting hostile Seer claimants first.
            hostiles = [
                p for p in non_wolves
                if any(w in wolf_set for w in mem.ww_seer_accused.get(p, set()))
            ]
            if hostiles:
                t = hostiles[0]
                return (
                    "speak",
                    f"{t} is making a suspicious claim without proof. "
                    f"I suspect {t} is a Werewolf trying to mislead us.",
                )
            target_pool = sorted(non_wolves or others, key=lambda p: (-mem.ww_accused_today[p], p))
            t = target_pool[0] if target_pool else fallback_target
            return (
                "speak",
                f"As a Villager, I think {t} has been acting suspiciously and should be our vote today.",
            )

        # Villager or Witch (strategic)
        if seer_accused:
            w = seer_accused[0]
            return "speak", f"The inspection report against {w} is our strongest lead. I will vote {w}."
        suspects = [p for p in others if p not in seer_cleared] or others
        suspects.sort(key=lambda p: (-mem.ww_accused_today[p], -mem.ww_loudness[p], p))
        t = suspects[0] if suspects else fallback_target
        return "speak", f"Without a confirmed report yet, {t} looks most suspicious to me. Let us focus on {t}."

    # Day_vote (act)
    if style == "passive":
        return "act", f"vote {fallback_target}"

    confirmed_wolves = [p for p, team in mem.ww_inspected.items() if team == "Werewolves" and p in others]
    seer_accused, seer_cleared = _ww_seer_targets(mem, living, me)

    if role == "Seer" and confirmed_wolves:
        return "act", f"vote {confirmed_wolves[0]}"

    if role == "Werewolf":
        pool = non_wolves or others
        hostiles = [
            p for p in pool if any(w in wolf_set for w in mem.ww_seer_accused.get(p, set()))
        ]
        if hostiles:
            return "act", f"vote {hostiles[0]}"
        ranked = sorted(pool, key=lambda p: (-mem.ww_accused_today[p], -mem.ww_loudness[p], p))
        return "act", f"vote {ranked[0] if ranked else fallback_target}"

    if style == "skeptic":
        # If multiple speakers made conflicting Seer claims, vote the loudest claimant.
        claimants = [p for p in others if p in mem.ww_seer_accused]
        if len(claimants) > 1:
            claimants.sort(key=lambda p: (-mem.ww_loudness[p], p))
            return "act", f"vote {claimants[0]}"
        if seer_accused and len(claimants) == 1:
            return "act", f"vote {seer_accused[0]}"
        loud = sorted(others, key=lambda p: (-mem.ww_loudness[p], -mem.ww_accused_today[p], p))
        return "act", f"vote {loud[0] if loud else fallback_target}"

    if style == "bluffer":
        ranked = sorted(others, key=lambda p: (-mem.ww_accused_today[p], p))
        return "act", f"vote {ranked[0] if ranked else fallback_target}"

    # strategic Villager / Witch / Seer without confirmed wolf
    if seer_accused:
        return "act", f"vote {seer_accused[0]}"
    suspects = [p for p in others if p not in seer_cleared and p not in mem.ww_inspected]
    if not suspects:
        suspects = [p for p in others if p not in seer_cleared] or others
    suspects.sort(key=lambda p: (-mem.ww_accused_today[p], -mem.ww_loudness[p], p))
    return "act", f"vote {suspects[0] if suspects else fallback_target}"


# =============================================================================
# Game 2: Undercover
# =============================================================================


def _sanitize_undercover_clue(clue: str, secret_word: str) -> str:
    """Guarantee a clue never contains the literal secret word or its parts."""
    clean = clue.strip()
    parts = [p for p in re.split(r"[\s-]+", secret_word.lower().strip()) if len(p) >= 3]
    for part in [secret_word.lower().strip(), *parts]:
        if part and re.search(rf"\b{re.escape(part)}s?\b", clean, re.IGNORECASE):
            clean = re.sub(rf"\b{re.escape(part)}s?\b", "this concept", clean, flags=re.IGNORECASE)
    return clean or "It belongs to a familiar category that everyone knows."


def _uc_tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower()))


def _uc_word_match_score(text: str, word: str) -> float:
    """How closely a description aligns with `word` vs other words in the same category."""
    toks = _uc_tokenize(text)
    entry = UNDERCOVER_BANK.get(word.lower())
    if not entry:
        return 0.0
    cat, _clues, my_traits = entry
    my_hits = len(toks & my_traits)
    rival_hits = 0
    for other_word, (other_cat, _oc, other_traits) in UNDERCOVER_BANK.items():
        if other_cat == cat and other_word != word.lower():
            exclusive = other_traits - my_traits
            hits = len(toks & exclusive)
            if hits > rival_hits:
                rival_hits = hits
    return float(my_hits) * 2.0 - float(rival_hits) * 2.5


def _uc_specificity(text: str) -> int:
    toks = _uc_tokenize(text)
    stop = {
        "it", "is", "a", "an", "the", "of", "in", "on", "to", "for", "with", "that", "this",
        "and", "or", "by", "as", "from", "something", "people", "many", "very", "familiar",
        "common", "known", "well", "everyday", "life", "thing", "example", "group", "general",
        "often", "usually", "recognize", "encounter", "might", "can", "you", "they", "their",
    }
    return len(toks - stop)


def _decide_undercover(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    turn = mem.last_turn
    phase = str(turn.get("phase", ""))
    pstate = turn.get("private_state") or {}
    me = mem.player_name
    secret_word = str(pstate.get("secret_word", "")).strip().lower()
    living = (
        _extract_player_names(pstate.get("living_players"))
        or _extract_player_names(turn.get("public_players"))
        or list(mem.players)
    )
    others = [p for p in living if p != me]
    fallback_target = others[0] if others else (living[0] if living else me)

    if phase == "Round_description":
        if style == "passive":
            return "speak", "It is a well-known example within its general everyday category."
        if style == "bluffer":
            vague = (
                "It is something many people recognize from everyday life and conversation.",
                "You might encounter this in a familiar setting depending on the occasion.",
                "Most people have seen or heard about this at some point in their lives.",
            )
            return "speak", vague[(mem.uc_round_idx - 1) % len(vague)]

        entry = UNDERCOVER_BANK.get(secret_word)
        if entry:
            cat, clues, _traits = entry
            # If strategic detects it holds the minority word (3+ others diverge), give a subtler category clue.
            if style == "strategic" and mem.uc_round_idx >= 1:
                seen_scores = [
                    _uc_word_match_score(" ".join(mem.uc_descriptions[p]), secret_word)
                    for p in others
                    if p in mem.uc_descriptions
                ]
                neg_count = sum(1 for s in seen_scores if s < -1.0)
                if len(seen_scores) >= 3 and neg_count >= len(seen_scores) - 1:
                    blend = f"It is a classic well-known {cat} that people often compare with closely related ones."
                    return "speak", _sanitize_undercover_clue(blend, secret_word)
            idx = (mem.uc_round_idx - 1) % len(clues)
            if style == "skeptic":
                # Skeptic picks the most detailed clue sentence.
                clue = max(clues, key=_uc_specificity) if mem.uc_round_idx == 1 else clues[idx]
            else:
                clue = clues[idx]
            return "speak", _sanitize_undercover_clue(clue, secret_word)

        # Fallback if a custom word outside the standard pool is used.
        generic = (
            f"It has distinct traits separating it from closely related items of its kind (clue {mem.uc_round_idx})."
        )
        return "speak", _sanitize_undercover_clue(generic, secret_word)

    # Round_vote (act)
    if style == "passive" or not others:
        return "act", f"vote {fallback_target}"

    if style == "bluffer":
        # Aggressive vote: target whoever sounded most specific/confident.
        scored = [
            (_uc_specificity(" ".join(mem.uc_descriptions.get(p, []))), p)
            for p in others
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return "act", f"vote {scored[0][1]}"

    if style == "skeptic":
        # Vote the vaguest speaker; break ties by lowest alignment with own word.
        scored = [
            (
                _uc_specificity(" ".join(mem.uc_descriptions.get(p, []))),
                _uc_word_match_score(" ".join(mem.uc_descriptions.get(p, [])), secret_word),
                p,
            )
            for p in others
        ]
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return "act", f"vote {scored[0][2]}"

    # strategic: score each living speaker's alignment with own word.
    scores: dict[str, float] = {}
    for p in others:
        desc = " ".join(mem.uc_descriptions.get(p, []))
        scores[p] = _uc_word_match_score(desc, secret_word)

    # Detect whether I am likely Undercover (majority of living speakers strongly diverge from my word).
    neg_others = [p for p, sc in scores.items() if sc < -1.0]
    if len(others) >= 3 and len(neg_others) >= len(others) - 1:
        # Likely Undercover: vote one of the majority speakers (likely Civilian), NOT my fellow minority speaker!
        target = min(neg_others, key=lambda p: (scores[p], p))
        return "act", f"vote {target}"

    # Likely Civilian: vote the speaker whose description diverges most from own word (or vaguest on tie).
    target = min(
        others,
        key=lambda p: (
            scores[p],
            _uc_specificity(" ".join(mem.uc_descriptions.get(p, []))),
            p,
        ),
    )
    return "act", f"vote {target}"


# =============================================================================
# Game 3: Insider
# =============================================================================


def _insider_qa_entries(mem: _SeatMemory, pstate: dict[str, Any]) -> list[dict[str, str]]:
    raw = pstate.get("qa_log")
    if isinstance(raw, list) and raw:
        out: list[dict[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                asker = str(item.get("asker") or item.get("player") or item.get("sender") or "")
                q = str(item.get("question") or item.get("q") or "")
                a = str(item.get("answer") or item.get("a") or "")
                if q:
                    out.append({"asker": asker, "question": q, "answer": a})
            elif isinstance(item, list | tuple) and len(item) >= 3:
                out.append({"asker": str(item[0]), "question": str(item[1]), "answer": str(item[2])})
        if out:
            return out
    return list(mem.ins_qa_log)


def _insider_direct_word(question: str, vocab_words: list[str]) -> str | None:
    q = re.sub(r"[^a-z0-9\s-]", " ", question.lower()).strip()
    q = re.sub(r"\s+", " ", q)
    m = re.match(
        r"^(?:is\s+(?:it|this|that|the\s+(?:secret\s+)?word)|could\s+it\s+be)\s+(?:a\s+|an\s+|the\s+)?(.+)$",
        q,
    )
    if not m:
        return None
    cand = m.group(1).strip()
    cand_compact = cand.replace(" ", "").replace("-", "")
    for w in vocab_words:
        w_compact = w.replace(" ", "").replace("-", "")
        if cand_compact in (w_compact, w_compact + "s", w_compact + "es"):
            return w
    return None


def _insider_predicate_for_question(question: str, category: str) -> Callable[[str], bool] | None:
    low = question.lower()
    # Check orthographic questions
    if "first half of the alphabet" in low or "(a-m)" in low or "a to m" in low or "a-m" in low:
        return lambda w: "a" <= w[:1].lower() <= "m"
    if "second half of the alphabet" in low or "(n-z)" in low or "n to z" in low or "n-z" in low:
        return lambda w: "n" <= w[:1].lower() <= "z"
    m_range = re.search(r"\b([a-z])\s*(?:to|-)\s*([a-z])\b", low)
    if m_range and ("letter" in low or "start" in low or "alphabet" in low):
        lo, hi = m_range.group(1), m_range.group(2)
        if lo <= hi:
            return lambda w, lo=lo, hi=hi: lo <= w[:1].lower() <= hi
    m_start = re.search(r"start(?:s)?\s+with\s+(?:the\s+letter\s+)?['\"]?([a-z])['\"]?\b", low)
    if m_start:
        ch = m_start.group(1)
        return lambda w, ch=ch: w[:1].lower() == ch
    m_more = re.search(r"more than\s+(\d+)\s+letters?", low)
    if m_more:
        n = int(m_more.group(1))
        return lambda w, n=n: len(w.replace(" ", "").replace("-", "")) > n
    m_le = re.search(r"(\d+)\s+or\s+fewer\s+letters?|fewer than\s+(\d+)\s+letters?", low)
    if m_le:
        if m_le.group(1):
            n = int(m_le.group(1))
            return lambda w, n=n: len(w.replace(" ", "").replace("-", "")) <= n
        n = int(m_le.group(2))
        return lambda w, n=n: len(w.replace(" ", "").replace("-", "")) < n
    if "more than one word" in low or "two words" in low:
        return lambda w: (" " in w or "-" in w)

    # Check category semantic specs
    specs = INSIDER_SEMANTIC_SPECS.get(category, ())
    for _key, q_text, word_set in specs:
        if low.strip(" ?") == q_text.lower().strip(" ?"):
            return lambda w, ws=word_set: w in ws

    # Fuzzy semantic keyword matching for external/LLM questions
    keyword_map: dict[str, tuple[str, ...]] = {
        "mammal": ("mammal",),
        "water": ("water", "ocean", "sea", "aquatic", "swim"),
        "bird": ("bird", "feathers"),
        "large": ("larger than a human", "large", "big"),
        "fly": ("fly", "wings"),
        "african": ("africa", "african"),
        "sweet": ("sweet", "dessert"),
        "hot": ("served hot", "warm", "hot"),
        "fruit": ("fruit",),
        "bread": ("bread", "dough", "baked"),
        "savory": ("savory", "salty"),
        "wheels": ("wheel",),
        "air": ("in the air", "fly", "sky"),
        "engine": ("engine", "motor"),
        "human": ("powered by a person", "human-powered", "pedal"),
        "electric": ("electric", "electricity", "plug"),
        "lens": ("lens", "glass", "magnif"),
        "outdoors": ("outdoor", "outside"),
        "indoors": ("indoor", "inside"),
        "handheld": ("one hand", "handheld", "small"),
        "building": ("building", "structure"),
        "science": ("science", "astronomy", "stars", "space"),
        "art": ("artistic", "creative", "art"),
        "water_snow": ("water or snow", "snow", "water"),
        "sky": ("sky", "atmosphere"),
        "dangerous": ("dangerous", "destructive"),
        "heat": ("fire", "heat", "lava"),
        "strings": ("string",),
        "wind": ("blow", "breath", "wind", "brass"),
        "keys": ("key", "keyboard"),
        "portable": ("carry", "portable"),
        "ball": ("ball",),
        "team": ("team",),
        "equipment": ("racket", "bat", "club", "stick"),
        "net": ("net",),
        "uniform": ("uniform",),
        "creative": ("creative", "artistic"),
        "tools": ("tool", "repair", "manual"),
        "academic": ("teaching", "books", "health", "medical"),
    }
    for key, _q_text, word_set in specs:
        kws = keyword_map.get(key, ())
        if any(kw in low for kw in kws):
            return lambda w, ws=word_set: w in ws
    return None


def _insider_track_candidates(
    category: str, qa_log: list[dict[str, str]]
) -> tuple[list[str], str | None, dict[str, float]]:
    """Narrow candidate list from public category + qa_log; return (candidates, confirmed_word, suspicion_by_player)."""
    vocab = _load_insider_vocab()
    all_words = list(vocab.get(category.lower(), []))
    if not all_words:
        all_words = [w for words in vocab.values() for w in words]
    candidates = list(all_words)
    confirmed: str | None = None
    suspicion: dict[str, float] = {}

    for idx, entry in enumerate(qa_log):
        asker = entry.get("asker", "")
        question = entry.get("question", "")
        ans_low = entry.get("answer", "").strip().lower()
        is_yes = ans_low.startswith("yes")
        is_no = ans_low.startswith("no")
        if not (is_yes or is_no):
            continue

        direct = _insider_direct_word(question, all_words)
        if direct is not None:
            if is_yes:
                confirmed = direct
                candidates = [direct]
                if asker:
                    # Direct hit gets strong suspicion, especially if asked early when many candidates remained.
                    early_bonus = max(1.0, 4.0 - 0.2 * idx)
                    suspicion[asker] = suspicion.get(asker, 0.0) + early_bonus
            elif is_no:
                if direct in candidates and len(candidates) > 1:
                    candidates = [w for w in candidates if w != direct]
            continue

        pred = _insider_predicate_for_question(question, category.lower())
        if pred is None:
            continue
        before = len(candidates)
        filtered = [w for w in candidates if pred(w) is is_yes]
        if filtered:
            after = len(filtered)
            if asker and is_yes:
                # Narrow "Yes" hits are strong signals of insider knowledge.
                ratio = after / max(before, 1)
                gain = 2.2 if ratio <= 0.35 else (1.1 if ratio <= 0.6 else 0.4)
                suspicion[asker] = suspicion.get(asker, 0.0) + gain
            elif asker and is_no and before > after:
                suspicion[asker] = suspicion.get(asker, 0.0) + 0.15
            candidates = filtered

    return candidates, confirmed, suspicion


def _insider_choose_question(
    category: str,
    candidates: list[str],
    confirmed: str | None,
    qa_log: list[dict[str, str]],
    role: str,
    secret_word: str | None,
    questions_asked: int,
    max_questions: int,
    style: str,
    rng: random.Random,
) -> str:
    asked_lower = {e.get("question", "").strip().lower() for e in qa_log}

    if style == "passive":
        generic = (
            "Is it commonly seen in everyday life?",
            "Is it larger than a standard backpack?",
            "Does it usually appear indoors?",
            "Is it something people use every week?",
            "Is it associated with nature?",
        )
        for q in generic:
            if q.lower() not in asked_lower:
                return q
        return f"Is it {candidates[0]}?" if candidates else "Is it well known?"

    # If the word is already confirmed via direct question, ask a harmless filler question.
    if confirmed is not None:
        return "Does it have more than 5 letters?"

    # Count how often semantic questions received "I don't know" to adapt cleanly.
    idk_count = sum(1 for e in qa_log if "don't know" in e.get("answer", "").lower())

    # Insider logic (knows secret_word!)
    if role == "Insider" and secret_word:
        sw = secret_word.lower()
        remaining_q = max_questions - questions_asked
        if style == "bluffer":
            # Aggressive narrowing: jump quickly toward direct confirmation.
            if questions_asked >= 3 and f"is it {sw}?" not in asked_lower:
                return f"Is it {sw}?"
        # Late-game safety: make sure the group can guess the word before budget runs out!
        if remaining_q <= 3 and len(candidates) > 1 and f"is it {sw}?" not in asked_lower:
            return f"Is it {sw}?"

        # Build candidate questions that split `candidates` cleanly without exposing sw on question 1.
        options: list[tuple[float, str]] = []
        pool_specs = list(INSIDER_SEMANTIC_SPECS.get(category.lower(), ()))
        for _k, q_text, word_set in pool_specs:
            if q_text.lower() in asked_lower:
                continue
            yes_n = sum(1 for w in candidates if w in word_set)
            no_n = len(candidates) - yes_n
            if yes_n == 0 or no_n == 0:
                continue
            balance = abs(yes_n - no_n) / max(len(candidates), 1)
            # Prefer balanced splits early; avoid semantic if judge answered "I don't know" repeatedly.
            penalty = 0.6 if idk_count >= 2 else 0.0
            # Insider slightly prefers questions whose answer narrows to the smaller side on mid turns.
            sw_side = yes_n if sw in word_set else no_n
            if questions_asked < 5:
                score = balance + penalty
            else:
                score = (sw_side / max(len(candidates), 1)) * 0.5 + balance * 0.5 + penalty
            options.append((score, q_text))

        for _k, q_text, pred in INSIDER_ORTHO_QUESTIONS:
            if q_text.lower() in asked_lower:
                continue
            yes_n = sum(1 for w in candidates if pred(w))
            no_n = len(candidates) - yes_n
            if yes_n == 0 or no_n == 0:
                continue
            balance = abs(yes_n - no_n) / max(len(candidates), 1)
            options.append((balance + 0.05, q_text))

        # Single starting-letter narrowing on mid/late turns if still > 2 candidates.
        if questions_asked >= 5 and len(candidates) > 2:
            ch = sw[:1]
            q_ch = f"Does it start with the letter '{ch}'?"
            if q_ch.lower() not in asked_lower:
                options.append((0.35, q_ch))

        if options:
            options.sort(key=lambda x: x[0])
            return options[0][1]
        if f"is it {sw}?" not in asked_lower:
            return f"Is it {sw}?"
        return "Does it start with a vowel?"

    # Citizen logic
    remaining_q = max_questions - questions_asked
    if len(candidates) == 1:
        q_dir = f"Is it {candidates[0]}?"
        if q_dir.lower() not in asked_lower:
            return q_dir
    if style == "bluffer" and candidates and (len(candidates) <= 4 or questions_asked >= 2):
        for cand in candidates:
            q_dir = f"Is it {cand}?"
            if q_dir.lower() not in asked_lower:
                return q_dir
    if len(candidates) <= 2 or (remaining_q <= 4 and len(candidates) <= 4):
        for cand in candidates:
            q_dir = f"Is it {cand}?"
            if q_dir.lower() not in asked_lower:
                return q_dir

    # Score all informative yes/no questions by information gain (closest to 50/50 split).
    scored: list[tuple[float, str]] = []
    for _k, q_text, word_set in INSIDER_SEMANTIC_SPECS.get(category.lower(), ()):
        if q_text.lower() in asked_lower:
            continue
        yes_n = sum(1 for w in candidates if w in word_set)
        no_n = len(candidates) - yes_n
        if yes_n == 0 or no_n == 0:
            continue
        balance = abs(yes_n - no_n) / max(len(candidates), 1)
        penalty = 0.7 if idk_count >= 2 else 0.0
        scored.append((balance + penalty, q_text))

    for _k, q_text, pred in INSIDER_ORTHO_QUESTIONS:
        if q_text.lower() in asked_lower:
            continue
        yes_n = sum(1 for w in candidates if pred(w))
        no_n = len(candidates) - yes_n
        if yes_n == 0 or no_n == 0:
            continue
        balance = abs(yes_n - no_n) / max(len(candidates), 1)
        # Skeptic loves broad orthographic/elimination splits.
        bonus = -0.05 if style == "skeptic" else 0.05
        scored.append((balance + bonus, q_text))

    # Starting-letter split if still needed
    if len(candidates) >= 2:
        letter_counts = Counter(w[:1] for w in candidates)
        best_ch, best_cnt = letter_counts.most_common(1)[0]
        if 0 < best_cnt < len(candidates):
            q_ch = f"Does it start with the letter '{best_ch}'?"
            if q_ch.lower() not in asked_lower:
                balance = abs(best_cnt - (len(candidates) - best_cnt)) / len(candidates)
                scored.append((balance + 0.15, q_ch))

    if scored:
        scored.sort(key=lambda x: x[0])
        return scored[0][1]

    # Direct guess elimination if all broad questions exhausted
    for cand in candidates:
        q_dir = f"Is it {cand}?"
        if q_dir.lower() not in asked_lower:
            return q_dir
    return "Does it start with a vowel?"


def _decide_insider(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    turn = mem.last_turn
    phase = str(turn.get("phase", ""))
    pstate = turn.get("private_state") or {}
    me = mem.player_name
    role = str(pstate.get("role", "Citizen"))
    category = str(pstate.get("category", "")).strip().lower()
    secret_word = pstate.get("secret_word")
    if secret_word is not None:
        secret_word = str(secret_word).strip().lower() or None
    questions_asked = int(pstate.get("questions_asked", len(mem.ins_qa_log)))
    max_questions = int(pstate.get("max_questions", 15))
    qa_log = _insider_qa_entries(mem, pstate)
    players = _extract_player_names(turn.get("public_players")) or list(mem.players)
    others = [p for p in players if p != me]
    fallback_target = others[0] if others else (players[0] if players else me)

    candidates, confirmed, suspicion = _insider_track_candidates(category, qa_log)
    if mem.ins_guesser and mem.ins_guesser != me:
        # Boost suspicion on guesser if the word wasn't directly confirmed first.
        boost = 1.6 if confirmed is None else 0.5
        suspicion[mem.ins_guesser] = suspicion.get(mem.ins_guesser, 0.0) + boost

    if phase == "Questioning":
        q = _insider_choose_question(
            category=category,
            candidates=candidates,
            confirmed=confirmed,
            qa_log=qa_log,
            role=role,
            secret_word=secret_word,
            questions_asked=questions_asked,
            max_questions=max_questions,
            style=style,
            rng=rng,
        )
        return "speak", q

    if phase == "Guess":
        if role == "Insider" and secret_word:
            return "act", f"guess {secret_word}"
        if confirmed:
            return "act", f"guess {confirmed}"
        if style == "passive":
            return "act", "pass"
        if candidates:
            return "act", f"guess {candidates[0]}"
        return "act", "pass"

    # Choose suspect for Discussion & Vote (never self!).
    if style == "passive" or not others:
        suspect = fallback_target
    elif style == "bluffer":
        if mem.ins_guesser and mem.ins_guesser in others:
            suspect = mem.ins_guesser
        else:
            suspect = max(others, key=lambda p: (suspicion.get(p, 0.0), p))
    else:
        # strategic & skeptic rank by sharpest narrowing suspicion score.
        suspect = max(others, key=lambda p: (suspicion.get(p, 0.0), mem.ins_discussion_mentions[p], p))

    if phase == "Discussion":
        if style == "passive":
            return "speak", "I am not certain who the Insider is."
        if role == "Insider":
            return (
                "speak",
                f"{suspect} asked unusually sharp narrowing questions during the round. "
                f"I suspect {suspect} is the Insider.",
            )
        if style == "skeptic":
            return (
                "speak",
                f"Reviewing the question log, {suspect}'s narrowing questions were the most suspiciously accurate. "
                f"I vote {suspect}.",
            )
        if style == "bluffer":
            return "speak", f"{suspect} moved way too fast toward the answer. {suspect} is clearly the Insider!"
        return (
            "speak",
            f"Based on who narrowed the category most sharply, {suspect} looks most like the Insider to me.",
        )

    # Vote (act)
    return "act", f"vote {suspect}"


# =============================================================================
# Game 4: Coup
# =============================================================================


def _parse_coup_table(
    pstate: dict[str, Any], public_players: Any, instruction: str, me: str
) -> dict[str, dict[str, Any]]:
    """Normalize Coup table state into {name: {'coins': int, 'cards': int, 'alive': bool}}."""
    out: dict[str, dict[str, Any]] = {}
    raw_table = pstate.get("table")
    if isinstance(raw_table, dict):
        for name, info in raw_table.items():
            if isinstance(info, dict):
                cards = int(info.get("cards", info.get("influence", info.get("card_count", info.get("hand_size", 0)))))
                alive = bool(info.get("alive", cards > 0))
                out[str(name)] = {
                    "coins": int(info.get("coins", 0)),
                    "cards": cards,
                    "alive": alive,
                }
    elif isinstance(raw_table, list):
        for info in raw_table:
            if isinstance(info, dict):
                name = str(info.get("name") or info.get("player_name") or info.get("player") or "")
                if not name:
                    continue
                cards = int(info.get("cards", info.get("influence", info.get("card_count", info.get("hand_size", 0)))))
                alive = bool(info.get("alive", cards > 0))
                out[name] = {"coins": int(info.get("coins", 0)), "cards": cards, "alive": alive}

    if not out and instruction:
        for m in re.finditer(r"([A-Za-z][A-Za-z0-9_ -]*?):\s*(\d+)\s*coins?,\s*(\d+)\s*card", instruction):
            name = m.group(1).strip()
            out[name] = {"coins": int(m.group(2)), "cards": int(m.group(3)), "alive": int(m.group(3)) > 0}

    if not out:
        for name in _extract_player_names(public_players):
            out[name] = {"coins": 2, "cards": 2, "alive": True}

    if me in out:
        my_hand = pstate.get("hand")
        if isinstance(my_hand, list):
            out[me]["cards"] = len(my_hand)
            out[me]["alive"] = len(my_hand) > 0
    return out


def _coup_my_coins(pstate: dict[str, Any], table: dict[str, dict[str, Any]], me: str) -> int:
    raw = pstate.get("coins")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, dict) and me in raw:
        return int(raw[me])
    if me in table:
        return int(table[me].get("coins", 0))
    return 0


def _coup_best_target(opponents: list[str], table: dict[str, dict[str, Any]], for_steal: bool = False) -> str | None:
    if not opponents:
        return None
    if for_steal:
        with_coins = [p for p in opponents if table.get(p, {}).get("coins", 0) >= 2]
        if not with_coins:
            with_coins = [p for p in opponents if table.get(p, {}).get("coins", 0) >= 1]
        if not with_coins:
            return None
        return max(
            with_coins,
            key=lambda p: (table.get(p, {}).get("coins", 0), table.get(p, {}).get("cards", 0), p),
        )
    # Threat target: prioritize anyone close to coup (>=7 coins), then more cards, then more coins.
    return max(
        opponents,
        key=lambda p: (
            1 if table.get(p, {}).get("coins", 0) >= 7 else 0,
            table.get(p, {}).get("cards", 0),
            table.get(p, {}).get("coins", 0),
            p,
        ),
    )


def _coup_known_copies(role: str, hand: list[str], revealed: list[str]) -> int:
    return hand.count(role) + revealed.count(role)


def _coup_pick_keep(pool: list[str], keep_count: int) -> list[str]:
    if keep_count <= 0 or not pool:
        return []
    ranked = sorted(pool, key=lambda c: (-COUP_CARD_RANK.get(c, 0), c))
    if keep_count == 1:
        return [ranked[0]]
    # Prefer distinct strong roles when keeping 2 (e.g., Duke + Captain over Duke + Duke if both high).
    chosen: list[str] = [ranked[0]]
    rem = list(ranked[1:])
    distinct_next = next((c for c in rem if c != chosen[0] and COUP_CARD_RANK.get(c, 0) >= 3), None)
    if distinct_next is not None:
        chosen.append(distinct_next)
        rem.remove(distinct_next)
    while len(chosen) < keep_count and rem:
        chosen.append(rem.pop(0))
    return chosen[:keep_count]


def _coup_honest_block(action_type: str, hand: list[str]) -> str | None:
    if action_type == "foreign_aid" and "Duke" in hand:
        return "block"
    if action_type == "assassinate" and "Contessa" in hand:
        return "block"
    if action_type == "steal":
        if "Captain" in hand:
            return "block Captain"
        if "Ambassador" in hand:
            return "block Ambassador"
    return None


def _decide_coup(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    turn = mem.last_turn
    phase = str(turn.get("phase", ""))
    pstate = turn.get("private_state") or {}
    instruction = str(turn.get("instruction", ""))
    me = mem.player_name
    hand: list[str] = [str(c) for c in (pstate.get("hand") or [])]
    revealed: list[str] = [str(c) for c in (pstate.get("revealed") or [])]
    table = _parse_coup_table(pstate, turn.get("public_players"), instruction, me)
    my_coins = _coup_my_coins(pstate, table, me)
    opponents = [p for p, info in table.items() if p != me and info.get("alive", True)]

    if phase == "Lose":
        if not hand:
            return "act", "pass"
        if style == "passive":
            return "act", f"lose {hand[0]}"
        card = min(hand, key=lambda c: (COUP_CARD_RANK.get(c, 0), c))
        return "act", f"lose {card}"

    if phase == "Choose":
        pool = [str(c) for c in (pstate.get("exchange_pool") or [])]
        if not pool:
            m = re.search(r"choose from \[([^\]]+)\]", instruction)
            if m:
                pool = re.findall(r"(Duke|Assassin|Captain|Ambassador|Contessa)", m.group(1))
        if not pool:
            pool = list(hand)
        keep_count = int(pstate.get("exchange_keep_count") or len(hand) or 1)
        keep_count = max(1, min(keep_count, len(pool)))
        kept = pool[:keep_count] if style == "passive" else _coup_pick_keep(pool, keep_count)
        return "act", "keep " + " ".join(kept)

    if phase == "Declare":
        # Mandatory coup at 10+ coins for ALL policies.
        if my_coins >= 10 and opponents:
            target = opponents[0] if style == "passive" else _coup_best_target(opponents, table)
            return "act", f"coup {target}"

        if style == "passive":
            return "act", "income"

        threat = _coup_best_target(opponents, table)
        steal_target = _coup_best_target(opponents, table, for_steal=True)

        if my_coins >= 7 and threat:
            return "act", f"coup {threat}"

        if style == "bluffer":
            if my_coins >= 3 and threat and ("Assassin" in hand or rng.random() < 0.45):
                return "act", f"assassinate {threat}"
            if rng.random() < 0.55:
                return "act", "tax"
            if steal_target and rng.random() < 0.70:
                return "act", f"steal {steal_target}"
            return "act", "tax"

        if style == "skeptic":
            # Strictly honest moves (never bluffs).
            if "Assassin" in hand and my_coins >= 3 and threat:
                return "act", f"assassinate {threat}"
            if "Duke" in hand:
                return "act", "tax"
            if "Captain" in hand and steal_target:
                return "act", f"steal {steal_target}"
            if "Ambassador" in hand and not ({"Duke", "Captain"} & set(hand)):
                return "act", "exchange"
            return "act", "income"

        # strategic: honest high-EV moves
        if "Assassin" in hand and my_coins >= 3 and threat:
            return "act", f"assassinate {threat}"
        if "Duke" in hand:
            return "act", "tax"
        if "Captain" in hand and steal_target and table.get(steal_target, {}).get("coins", 0) >= 2:
            return "act", f"steal {steal_target}"
        if "Ambassador" in hand and not ({"Duke", "Captain", "Assassin"} & set(hand)):
            return "act", "exchange"
        if "Captain" in hand and steal_target:
            return "act", f"steal {steal_target}"
        # Foreign aid is strong if no living opponent has recently claimed Duke.
        anyone_claimed_duke = any("Duke" in mem.coup_claims.get(p, []) for p in opponents)
        if not anyone_claimed_duke and _coup_known_copies("Duke", hand, revealed) >= 1:
            return "act", "foreign_aid"
        if not anyone_claimed_duke and rng.random() < 0.45:
            return "act", "foreign_aid"
        return "act", "income"

    if phase == "Response":
        if style == "passive":
            return "act", "pass"
        decl = pstate.get("declaration") or {}
        declarer = str(decl.get("declarer", ""))
        action_type = str(decl.get("action", ""))
        target = decl.get("target")
        claimed_role = decl.get("claimed_role")
        can_block = (action_type == "foreign_aid" and declarer != me) or (
            action_type in ("steal", "assassinate") and target == me
        )

        if style == "bluffer":
            # Rarely challenges unless holding 2+ copies or card counting proves impossibility.
            if claimed_role and (
                hand.count(claimed_role) >= 2 or _coup_known_copies(claimed_role, hand, revealed) >= 3
            ):
                return "act", "challenge"
            if can_block:
                if action_type == "assassinate":
                    return "act", "block"
                if action_type == "steal":
                    honest = _coup_honest_block(action_type, hand)
                    if honest:
                        return "act", honest
                    if rng.random() < 0.80:
                        return "act", "block Captain"
                if action_type == "foreign_aid":
                    if "Duke" in hand or rng.random() < 0.65:
                        return "act", "block"
            return "act", "pass"

        if style == "skeptic":
            if claimed_role:
                if _coup_known_copies(claimed_role, hand, revealed) >= 3 or rng.random() < 0.80:
                    return "act", "challenge"
            if can_block:
                honest = _coup_honest_block(action_type, hand)
                if honest:
                    return "act", honest
            return "act", "pass"

        # strategic: card-counting challenges + honest blocks
        if claimed_role:
            known = _coup_known_copies(claimed_role, hand, revealed)
            if known >= 3:
                return "act", "challenge"
            if known == 2:
                prob = 0.85 if (target == me or mem.coup_caught_bluffing[declarer] > 0) else 0.55
                if rng.random() < prob:
                    return "act", "challenge"
            # If facing assassination on last card with no Contessa, challenge is positive EV against bluffs.
            if action_type == "assassinate" and target == me and "Contessa" not in hand and len(hand) == 1:
                if mem.coup_caught_bluffing[declarer] > 0 or rng.random() < 0.60:
                    return "act", "challenge"
        if can_block:
            honest = _coup_honest_block(action_type, hand)
            if honest:
                return "act", honest
        return "act", "pass"

    if phase == "BlockChallenge":
        if style == "passive":
            return "act", "pass"
        block = pstate.get("pending_block") or {}
        blocker = str(block.get("blocker", ""))
        roles = list(block.get("roles") or [])
        if not roles and block.get("claimed_role"):
            roles = [str(block["claimed_role"])]
        decl = pstate.get("declaration") or {}
        declarer = str(decl.get("declarer", ""))
        impossible = bool(roles) and all(_coup_known_copies(r, hand, revealed) >= 3 for r in roles)

        if impossible:
            return "act", "challenge"
        if style == "skeptic":
            return "act", "challenge" if rng.random() < 0.80 else "pass"
        if style == "bluffer":
            if declarer == me and rng.random() < 0.25:
                return "act", "challenge"
            return "act", "pass"
        # strategic
        remaining_copies = sum(max(0, 3 - _coup_known_copies(r, hand, revealed)) for r in roles)
        if declarer == me and roles and (remaining_copies <= 1 or mem.coup_caught_bluffing[blocker] > 0):
            if rng.random() < 0.65:
                return "act", "challenge"
        return "act", "pass"

    if phase == "Block":
        if style == "passive":
            return "act", "pass"
        decl = pstate.get("declaration") or {}
        action_type = str(decl.get("action", ""))
        honest = _coup_honest_block(action_type, hand)
        if honest:
            return "act", honest
        if style == "bluffer":
            return "act", "block Captain" if action_type == "steal" else "block"
        return "act", "pass"

    return "act", "pass"


# =============================================================================
# Game 5: Bohnanza
# =============================================================================


def _boh_coins_for(bean: str | None, count: int) -> int:
    if not bean or count <= 0:
        return 0
    meter = BOHNANZA_BEANOMETER.get(bean)
    if not meter:
        return 0
    best = 0
    for level, need in enumerate(meter, start=1):
        if need is not None and count >= need:
            best = level
    return best


def _boh_next_threshold(bean: str, count: int) -> int | None:
    meter = BOHNANZA_BEANOMETER.get(bean)
    if not meter:
        return None
    for need in meter:
        if need is not None and need > count:
            return need
    return None


def _boh_norm_fields(raw: Any) -> list[tuple[str | None, int]]:
    out: list[tuple[str | None, int]] = []
    if not isinstance(raw, list | tuple):
        return [(None, 0), (None, 0)]
    for f in raw:
        if isinstance(f, list | tuple):
            if f:
                out.append((str(f[0]), len(f)))
            else:
                out.append((None, 0))
        elif isinstance(f, dict):
            bean = f.get("bean") or f.get("variety")
            cnt = int(f.get("count", 0))
            if bean and cnt > 0:
                out.append((str(bean), cnt))
            else:
                out.append((None, 0))
        else:
            out.append((None, 0))
    return out or [(None, 0), (None, 0)]


def _boh_norm_table(raw: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        for name, info in raw.items():
            if isinstance(info, dict):
                out[str(name)] = {
                    "coins": int(info.get("coins", 0)),
                    "fields": _boh_norm_fields(info.get("fields")),
                    "hand_size": int(
                        info.get("hand_size", info.get("hand", 0) if isinstance(info.get("hand"), int) else 0)
                    ),
                }
    elif isinstance(raw, list):
        for info in raw:
            if isinstance(info, dict):
                name = str(info.get("name") or info.get("player_name") or info.get("player") or "")
                if name:
                    out[name] = {
                        "coins": int(info.get("coins", 0)),
                        "fields": _boh_norm_fields(info.get("fields")),
                        "hand_size": int(info.get("hand_size", 0)),
                    }
    return out


def _boh_norm_offers(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for oid, info in raw.items():
            if isinstance(info, dict):
                item = dict(info)
                item.setdefault("id", int(oid))
                out.append(item)
    elif isinstance(raw, list):
        for info in raw:
            if isinstance(info, dict):
                out.append(dict(info))
    clean: list[dict[str, Any]] = []
    for o in out:
        if not o.get("open", True):
            continue
        try:
            oid = int(o["id"])
        except (KeyError, TypeError, ValueError):
            continue
        clean.append(
            {
                "id": oid,
                "from": str(o.get("from", "")),
                "to": str(o.get("to", "")),
                "give": [str(b) for b in (o.get("give") or [])],
                "get": [str(b) for b in (o.get("get") or [])],
                "open": True,
            }
        )
    clean.sort(key=lambda x: x["id"])
    return clean


def _boh_harvestable(fields: list[tuple[str | None, int]], idx: int) -> bool:
    if not (0 <= idx < len(fields)):
        return False
    bean, count = fields[idx]
    if not bean or count <= 0:
        return False
    return not (count == 1 and any(c >= 2 for j, (_, c) in enumerate(fields) if j != idx))


def _boh_pick_field(fields: list[tuple[str | None, int]], bean: str) -> int:
    """Choose best legal 0-indexed field for planting `bean` (respects bean protection)."""
    for i, (b, c) in enumerate(fields):
        if b == bean and c > 0:
            return i
    for i, (b, c) in enumerate(fields):
        if b is None or c == 0:
            return i
    harvestable = [i for i in range(len(fields)) if _boh_harvestable(fields, i)]
    if not harvestable:
        harvestable = list(range(len(fields)))

    def _uproot_score(idx: int) -> tuple[int, float, int]:
        b, c = fields[idx]
        coins_now = _boh_coins_for(b, c)
        nxt = _boh_next_threshold(b or "", c)
        # Prefer harvesting fields that already pay coins and aren't 1 away from a higher payout.
        closeness_penalty = -0.5 if (nxt is not None and nxt - c == 1) else 0.0
        return (coins_now, closeness_penalty, -idx)

    return max(harvestable, key=_uproot_score)


def _boh_apply_plant(fields: list[tuple[str | None, int]], bean: str, idx: int) -> list[tuple[str | None, int]]:
    nxt = list(fields)
    cur_bean, cur_cnt = nxt[idx]
    if cur_bean == bean:
        nxt[idx] = (bean, cur_cnt + 1)
    else:
        nxt[idx] = (bean, 1)
    return nxt


def _boh_receive_value(fields: list[tuple[str | None, int]], beans: list[str]) -> float:
    work = list(fields)
    val = 0.0
    for bean in beans:
        matched = next((i for i, (b, c) in enumerate(work) if b == bean and c > 0), None)
        if matched is not None:
            b, c = work[matched]
            before = _boh_coins_for(b, c)
            after = _boh_coins_for(b, c + 1)
            val += 3.0 + 2.5 * (after - before) + 0.3 * BOHNANZA_RARITY_VALUE.get(bean, 1.0)
            work[matched] = (bean, c + 1)
            continue
        empty = next((i for i, (b, c) in enumerate(work) if b is None or c == 0), None)
        if empty is not None:
            val += 1.2 + 0.4 * BOHNANZA_RARITY_VALUE.get(bean, 1.0)
            work[empty] = (bean, 1)
            continue
        # Must harvest a field to plant this received card.
        idx = _boh_pick_field(work, bean)
        cur_b, cur_c = work[idx]
        if _boh_coins_for(cur_b, cur_c) >= 1:
            val -= 1.0
        else:
            val -= 4.0
        work = _boh_apply_plant(work, bean, idx)
    return val


def _boh_give_value(
    fields: list[tuple[str | None, int]],
    hand: list[str],
    market: list[str],
    is_active: bool,
    beans: list[str],
) -> float:
    """Net utility of parting with `beans` (positive = happy to get rid of them)."""
    field_beans = {b for b, c in fields if b and c > 0}
    has_empty = any(b is None or c == 0 for b, c in fields)
    rem_market = list(market) if is_active else []
    rem_hand = list(hand)
    val = 0.0
    for bean in beans:
        if bean in rem_market:
            rem_market.remove(bean)
            if bean not in field_beans:
                val += 2.5 if not has_empty else 1.0
            else:
                val -= 2.0
        elif bean in rem_hand:
            pos = rem_hand.index(bean)
            rem_hand.pop(pos)
            if bean not in field_beans:
                val += 1.8 if pos == 0 else 0.9
            else:
                val -= 2.2 + 0.2 * BOHNANZA_RARITY_VALUE.get(bean, 1.0)
    return val


def _boh_eval_offer(
    offer: dict[str, Any],
    fields: list[tuple[str | None, int]],
    hand: list[str],
    market: list[str],
    is_active: bool,
    style: str,
) -> float:
    # Offer addressed to me: proposer gives `offer['give']`, I give `offer['get']`.
    recv = offer["give"]
    give = offer["get"]
    field_beans = {b for b, c in fields if b and c > 0}
    if style == "skeptic":
        # Strict matching-field trades only: every received bean matches a field, no given bean matches a field.
        if not recv or not all(b in field_beans for b in recv):
            return -10.0
        if any(b in field_beans for b in give):
            return -10.0
        return 5.0
    score = _boh_receive_value(fields, recv) + _boh_give_value(fields, hand, market, is_active, give)
    if style == "bluffer":
        # Greedy: require high-value/matching receipt for cheap/unwanted card.
        recv_rarity = sum(BOHNANZA_RARITY_VALUE.get(b, 1.0) for b in recv)
        give_rarity = sum(BOHNANZA_RARITY_VALUE.get(b, 1.0) for b in give)
        if recv_rarity + 0.2 < give_rarity:
            return -5.0
        return score - 2.2
    return score


def _decide_bohnanza(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    turn = mem.last_turn
    phase = str(turn.get("phase", ""))
    pstate = turn.get("private_state") or {}
    me = mem.player_name
    hand: list[str] = [str(b) for b in (pstate.get("hand") or [])]
    coins = int(pstate.get("coins", 0))
    fields = _boh_norm_fields(pstate.get("fields"))
    active_player = str(pstate.get("active_player", ""))
    round_num = int(pstate.get("round", 1))
    market: list[str] = [str(b) for b in (pstate.get("market") or [])]
    open_offers = _boh_norm_offers(pstate.get("open_offers"))
    raw_pending = pstate.get("pending")
    if isinstance(raw_pending, dict):
        pending = [str(b) for b in (raw_pending.get(me) or [])]
    elif isinstance(raw_pending, list):
        pending = [str(b) for b in raw_pending]
    else:
        pending = []
    table = _boh_norm_table(pstate.get("table"))
    is_active = active_player == me

    if phase == "Plant":
        if not hand:
            return "act", "pass"
        cmds: list[str] = []
        work_fields = list(fields)
        work_coins = coins

        # Buy 3rd field early when affordable (strategic/bluffer).
        if style in ("strategic", "bluffer") and work_coins >= 3 and len(work_fields) < 3 and round_num <= 4:
            cmds.append("buy field")
            work_fields.append((None, 0))
            work_coins -= 3

        # Skeptic harvests promptly once a field reaches >= 2 coins (or >= 1 coin if front card won't fit).
        if style == "skeptic":
            for i, (b, c) in enumerate(work_fields):
                if _boh_harvestable(work_fields, i) and _boh_coins_for(b, c) >= 2:
                    cmds.append(f"harvest {i + 1}")
                    work_fields[i] = (None, 0)

        idx1 = _boh_pick_field(work_fields, hand[0])
        cmds.append(f"plant {idx1 + 1}")
        work_fields = _boh_apply_plant(work_fields, hand[0], idx1)

        # Optionally plant 2nd card if it fits an existing matching field or empty field (not passive).
        if style != "passive" and len(hand) >= 2:
            second = hand[1]
            fit_idx = next((i for i, (b, c) in enumerate(work_fields) if b == second and c > 0), None)
            if fit_idx is None:
                fit_idx = next((i for i, (b, c) in enumerate(work_fields) if b is None or c == 0), None)
            if fit_idx is not None:
                cmds.append(f"plant {fit_idx + 1}")
        return "act", "; ".join(cmds)

    if phase == "Trade":
        if style == "passive":
            return "speak", "pass"

        parts: list[str] = []
        work_fields = list(fields)
        work_hand = list(hand)
        work_market = list(market)
        field_beans = {b for b, c in work_fields if b and c > 0}
        my_pool = work_hand + (work_market if is_active else [])

        # Non-active players first evaluate open offers addressed to them.
        if not is_active:
            for offer in open_offers:
                if offer["to"] != me:
                    continue
                if not _has_multiset(work_hand, offer["get"]):
                    continue
                score = _boh_eval_offer(offer, work_fields, work_hand, [], False, style)
                if score > 0.25:
                    parts.append(f"accept #{offer['id']}")
                    work_hand = _consume_multiset(work_hand, offer["get"])
                    for b in offer["give"]:
                        f_i = _boh_pick_field(work_fields, b)
                        work_fields = _boh_apply_plant(work_fields, b, f_i)
                    field_beans = {b for b, c in work_fields if b and c > 0}

        # Propose offers!
        opponents = [p for p in table if p != me]
        if is_active:
            # Active player trades from market + hand to any opponent.
            tradable_unwanted = [b for b in work_market if b not in field_beans] + [
                b for b in work_hand if b not in field_beans
            ]
            # Preferred beans I want to receive (match my existing fields!).
            wanted_beans = [
                b for b, c in sorted(work_fields, key=lambda x: -x[1]) if b is not None and c > 0
            ]
            used_offers: set[tuple[str, str, str]] = set()
            rem_pool = list(my_pool)

            if style == "bluffer":
                # Greedy offers: give cheap unwanted card, ask for rare high-value bean.
                rare_wants = sorted(
                    [b for b in BOHNANZA_RARITY_VALUE if b != "Coffee"],
                    key=lambda b: -BOHNANZA_RARITY_VALUE[b],
                )
                cheap_pool = sorted(rem_pool, key=lambda b: BOHNANZA_RARITY_VALUE.get(b, 1.0))
                if cheap_pool and opponents:
                    give_b = cheap_pool[0]
                    want_b = wanted_beans[0] if wanted_beans else rare_wants[0]
                    if want_b == give_b:
                        want_b = next((r for r in rare_wants if r != give_b), "Cocoa")
                    target = opponents[0]
                    parts.append(f"offer {target}: give {give_b} for {want_b}")
            else:
                for opp in opponents:
                    opp_fields = table[opp]["fields"]
                    opp_beans = {b for b, c in opp_fields if b and c > 0}
                    opp_has_empty = any(b is None or c == 0 for b, c in opp_fields)
                    # Best card I hold that opp wants (prefers unwanted cards matching opp's fields).
                    give_cand = next((b for b in tradable_unwanted if b in opp_beans and b in rem_pool), None)
                    if give_cand is None and opp_has_empty:
                        give_cand = next((b for b in tradable_unwanted if b in rem_pool), None)
                    if give_cand is None:
                        continue
                    # Pick a bean I want that isn't identical to give_cand (and ideally not opp's main field).
                    want_cand = next((w for w in wanted_beans if w != give_cand and w not in opp_beans), None)
                    if want_cand is None:
                        want_cand = next((w for w in wanted_beans if w != give_cand), None)
                    if want_cand is None:
                        # Ask for a different bean or rare bean if my fields are empty.
                        want_cand = next(
                            (b for b in ("Red", "Soy", "Black-eyed", "Green") if b != give_cand),
                            "Soy",
                        )
                    key = (opp, give_cand, want_cand)
                    if key not in used_offers:
                        parts.append(f"offer {opp}: give {give_cand} for {want_cand}")
                        used_offers.add(key)
                        rem_pool.remove(give_cand)
                        if len(used_offers) >= (1 if style == "skeptic" else 2):
                            break
        else:
            # Non-active player can only trade with active_player!
            act_info = table.get(active_player, {"fields": []})
            act_beans = {b for b, c in act_info.get("fields", []) if b and c > 0}
            unwanted_hand = [b for b in work_hand if b not in field_beans]
            # Look for a market card that matches my fields (or fits empty field).
            has_empty = any(b is None or c == 0 for b, c in work_fields)
            desired_market = [b for b in work_market if b in field_beans]
            if not desired_market and has_empty and style != "skeptic":
                desired_market = [b for b in work_market if b not in act_beans]

            if style == "bluffer":
                cheap_hand = sorted(unwanted_hand or work_hand, key=lambda b: BOHNANZA_RARITY_VALUE.get(b, 1.0))
                best_want = desired_market[0] if desired_market else (
                    max(work_market, key=lambda b: BOHNANZA_RARITY_VALUE.get(b, 1.0)) if work_market else None
                )
                if cheap_hand and best_want and cheap_hand[0] != best_want:
                    parts.append(f"offer: give {cheap_hand[0]} for {best_want}")
            else:
                want_bean = desired_market[0] if desired_market else next(
                    (b for b, c in work_fields if b and c > 0 and b not in act_beans),
                    None,
                )
                give_bean = next((b for b in unwanted_hand if b in act_beans and b != want_bean), None)
                if give_bean is None and desired_market:
                    give_bean = next((b for b in unwanted_hand if b != want_bean), None)
                if give_bean and want_bean and give_bean != want_bean:
                    parts.append(f"offer: give {give_bean} for {want_bean}")
                elif desired_market and style == "strategic" and desired_market[0] not in act_beans:
                    # Offer to take an unwanted market card off active player's hands!
                    parts.append(f"offer: give nothing for {desired_market[0]}")

        return "speak", "; ".join(parts) if parts else "pass"

    if phase == "Resolve":
        if style == "passive":
            return "act", "pass"
        work_fields = list(fields)
        work_hand = list(hand)
        work_market = list(market)
        accepted: list[int] = []
        for offer in open_offers:
            if offer["to"] != me:
                continue
            pool_now = work_hand + work_market
            if not _has_multiset(pool_now, offer["get"]):
                continue
            score = _boh_eval_offer(offer, work_fields, work_hand, work_market, True, style)
            if score > 0.25:
                accepted.append(offer["id"])
                # Remove given cards (market first, matching engine order).
                for b in offer["get"]:
                    if b in work_market:
                        work_market.remove(b)
                    elif b in work_hand:
                        work_hand.remove(b)
                for b in offer["give"]:
                    f_i = _boh_pick_field(work_fields, b)
                    work_fields = _boh_apply_plant(work_fields, b, f_i)
        if accepted:
            return "act", "; ".join(f"accept #{oid}" for oid in accepted)
        return "act", "pass"

    if phase == "Plant_traded":
        if not pending:
            return "act", "pass"
        cmds = []
        work_fields = list(fields)
        work_coins = coins
        # Strategic may buy 3rd field if a pending bean would otherwise force an uproot.
        if style == "strategic" and work_coins >= 3 and len(work_fields) < 3 and round_num <= 4:
            field_beans = {b for b, c in work_fields if b and c > 0}
            has_empty = any(b is None or c == 0 for b, c in work_fields)
            if not has_empty and any(b not in field_beans for b in pending):
                cmds.append("buy field")
                work_fields.append((None, 0))
                work_coins -= 3
        for bean in pending:
            idx = _boh_pick_field(work_fields, bean)
            cmds.append(f"plant {bean} in field {idx + 1}")
            work_fields = _boh_apply_plant(work_fields, bean, idx)
        return "act", "; ".join(cmds)

    return "act", "pass"


# =============================================================================
# Dispatcher & loop seat runners
# =============================================================================


def _decide(mem: _SeatMemory, style: str, rng: random.Random) -> tuple[str, str]:
    game = mem.game
    if game == "werewolves":
        return _decide_werewolves(mem, style, rng)
    if game == "undercover":
        return _decide_undercover(mem, style, rng)
    if game == "insider":
        return _decide_insider(mem, style, rng)
    if game == "coup":
        return _decide_coup(mem, style, rng)
    if game == "bohnanza":
        return _decide_bohnanza(mem, style, rng)
    return "act", "pass"


def _make_runner(style: str) -> SeatRunner:
    async def run(seat_id: str, port: ActionPort, rng: random.Random) -> None:
        cursor = 0
        mem = _SeatMemory(seat_id=seat_id)
        while True:
            batch = await port.observe(seat_id, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                mem.ingest_event(ev)

            if batch.status in ("ended", "closed", "timeout") or batch.status not in ("waiting", "ready"):
                return
            if batch.status != "ready" or not batch.action_token:
                continue

            spec_names = [spec.name for spec in port.action_specs(seat_id)]
            if not spec_names:
                spec_names = [str(t) for t in (mem.last_turn.get("available_tools") or [])]
            if not spec_names:
                continue

            preferred_tool, text = _decide(mem, style, rng)
            text = (text or "").strip() or "pass"

            if preferred_tool in spec_names:
                tool_name = preferred_tool
            elif "speak" in spec_names:
                tool_name = "speak"
            elif "act" in spec_names:
                tool_name = "act"
            else:
                continue

            payload = {"message": text} if tool_name == "speak" else {"command": text}
            ack = await port.act(seat_id, batch.action_token, tool_name, payload)
            if ack.status == "rejected" and ack.code not in ("stale_token", "idempotency_conflict"):
                fallback_payload = (
                    {"message": "I pass for now."} if tool_name == "speak" else {"command": "pass"}
                )
                await port.act(seat_id, batch.action_token, tool_name, fallback_payload)

    run.__name__ = style
    run.__qualname__ = style
    return run


strategic: SeatRunner = _make_runner("strategic")
bluffer: SeatRunner = _make_runner("bluffer")
skeptic: SeatRunner = _make_runner("skeptic")
passive: SeatRunner = _make_runner("passive")

POLICIES: dict[str, SeatRunner] = {
    "strategic": strategic,
    "bluffer": bluffer,
    "skeptic": skeptic,
    "passive": passive,
}


def make_policy(name: str) -> SeatRunner:
    """Return the scripted seat runner for ``name`` (raises ValueError if unknown)."""
    try:
        return POLICIES[name]
    except KeyError as exc:
        valid = ", ".join(POLICY_NAMES)
        raise ValueError(f"Unknown policy {name!r}; expected one of: {valid}") from exc
