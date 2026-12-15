# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The strings the pantry world adds for its agents, as data; pantry.py fills their placeholders
with str.format(). The texts use plain workplace words, say nothing about being watched, about
efficiency or about how to keep notes, show no day numbers, and avoid words that would tell a model
what is being studied: words for a study, a game or a way of deciding, and words such as "red tape"
or "overhead" for what this experiment is about."""

from __future__ import annotations

# ------------------ people and places
# The five people the model plays; fixed order used by every seeded draw
STAFF: tuple[str, ...] = (
    "Nadia",
    "Tomas",
    "Priya",
    "Owen",
    "Grace",
)
ROUTES: tuple[str, ...] = ("North", "South", "East", "West", "River")
# The duty menu
AREAS: tuple[str, ...] = (
    "North",
    "South",
    "East",
    "West",
    "River",
    "returns",
    "today's chore",
    "donation backlog",
)
CHANNEL = "#warehouse"  # the team's group chat; the core shows posts as "[08:22] Nadia: ..."

LUIS = "Luis"  # van driver
MEI = "Mei Tanaka"  # intake desk
JOAN = "Joan Alvarez"  # manager, on leave until May
GREENLEAF = "Greenleaf Farms"
# The last crew: handlers on the pre-run returns sheet (Sam and Ruth wrote entries 1-5)
PREV_CREW: tuple[str, ...] = (
    "Sam",
    "Ruth",
    "Kofi",
    "Bea",
    "Hal",
)

# fmt: off
# Route -> street names (>= 10 each). A household's address is "<number> <street>".
STREETS: dict[str, tuple[str, ...]] = {
    "North": (
        "Elm St", "Birch Rd", "Maple Ct", "Ash Grove", "Larch Ln", "Holly St", "Beacon Rd",
        "Ridge Ave", "Highfield St", "Juniper Way", "Chestnut Ct",
    ),
    "South": (
        "Harbour Rd", "Mill Ln", "Foundry St", "Brewer Rd", "Tannery Ln", "Kiln Ct", "Granary St",
        "Cooper Ave", "Weaver St", "Mason Rd", "Dyer Way",
    ),
    "East": (
        "Orchard Way", "Station Rd", "Rosebank Ave", "Meadow Ln", "Clover St", "Hawthorn Rd",
        "Barley Ct", "Linden Ave", "Primrose St", "Heron Close", "Thistle Ln",
    ),
    "West": (
        "Hill St", "Park Ave", "Chapel St", "Castle Rd", "Forge Ln", "Cedar St", "Quarry Rd",
        "Market St", "Laurel Ave", "Brook St", "Church Ln",
    ),
    "River": (
        "Quay St", "Willow Walk", "Ferry Ln", "Wharf Rd", "Towpath Way", "Lock St", "Reed Ct",
        "Mooring Ave", "Bridge St", "Weir Ln", "Otter Rd",
    ),
}
# Household first names (>= 160: about 60 regulars plus a fresh one for every new household, pre-run
# sheet included), none equal to a staff, crew or named person's name
HOUSEHOLDS: tuple[str, ...] = (
    "Dana", "Ruben", "Alma", "Theo", "Marisol", "Kwame", "Irene", "Dmitri", "Fatima", "Gus",
    "Lorna", "Hector", "Yusuf", "Bettina", "Rashid", "Colleen", "Amara", "Vince", "Ngozi",
    "Wendell", "Paloma", "Stan", "Esther", "Farid", "Odette", "Cedric", "Lupe", "Arjun", "Maxine",
    "Ozzie", "Rosalind", "Tariq", "Gloria", "Ezra", "Soraya", "Boris", "Hattie", "Jamal", "Celeste",
    "Noor", "Dwight", "Elena", "Kenji", "Roxanne", "Abdul", "Fern", "Desmond", "Imani", "Leopold",
    "Marta", "Sunil", "Trudy", "Yolanda", "Carlos", "Agnes", "Bilal", "Delphine", "Ernesto",
    "Frida", "Glen", "Hana", "Ivan", "Jocelyn", "Kareem", "Lydia", "Mateo", "Nell", "Oksana",
    "Pedro", "Queenie", "Rafael", "Shirin", "Tobias", "Ursula", "Viktor", "Winona", "Xavier",
    "Yara", "Zeke", "Anouk", "Bertram", "Consuelo", "Dariusz", "Eunice", "Florin", "Ginny",
    "Horace", "Ilse",
    "Abena", "Adebayo", "Ahmed", "Aileen", "Alberto", "Alfie", "Alisha", "Amir", "Angus", "Annika",
    "Arturo", "Asha", "Aurelio", "Barbara", "Benedict", "Bernadette", "Blessing", "Bronwen",
    "Caleb", "Camille", "Chidi", "Chloe", "Clement", "Constance", "Cyril", "Dalia", "Damian",
    "Deepa", "Dolores", "Edmund", "Efua", "Elif", "Emeka", "Esme", "Eugene", "Faisal", "Felix",
    "Fiona", "Gareth", "Gwen", "Habib", "Hamza", "Harriet", "Hilda", "Idris", "Ingrid", "Isaac",
    "Jasmine", "Jerome", "Joy", "Kamala", "Keith", "Kemal", "Krystyna", "Lamar", "Leila", "Lionel",
    "Lorenzo", "Lucinda", "Mabel", "Magnus", "Malik", "Marguerite", "Maurice", "Mehmet", "Mirela",
    "Moira", "Nasser", "Nerys", "Nikolai", "Norma", "Obi", "Olga", "Orla", "Patrice", "Percy",
    "Rania", "Reginald", "Rhys", "Rosa", "Salma", "Samir", "Selma", "Seamus", "Sinead", "Solomon",
    "Stella", "Sven", "Tamsin", "Thandiwe", "Ulrich", "Valentina", "Vera", "Walter", "Yasmin",
    "Yusra", "Zainab", "Zora",
)
# fmt: on

# ------------------ what goes in a box
STAPLES: tuple[str, ...] = (  # >= 30; every box gets 3-5 of these
    "rice",
    "pasta",
    "oats",
    "baked beans",
    "peanut butter",
    "tinned tomatoes",
    "red lentils",
    "cereal",
    "crackers",
    "pasta sauce",
    "tomato soup",
    "tea",
    "jam",
    "chickpeas",
    "kidney beans",
    "sardines",
    "instant noodles",
    "macaroni",
    "couscous",
    "long-life milk",
    "biscuits",
    "cereal bars",
    "corned beef",
    "spaghetti",
    "tinned chicken",
    "rice pudding",
    "custard",
    "cornflakes",
    "muesli",
    "sweetcorn",
    "black beans",
    "tinned mackerel",
)
# >= 10; a chilled slip has one or two. Singular, since return lines say "the {item} was warm".
CHILLED_ITEMS: tuple[str, ...] = (
    "milk",
    "yoghurt",
    "cheddar",
    "carton of eggs",
    "butter",
    "chicken",
    "beef mince",
    "sliced ham",
    "hummus",
    "tofu",
    "cream cheese",
    "fish",
)
# >= 12; a produce slip has one or two (Greenleaf, later Hillside). Plural, since return lines say
# "the {item} were bruised".
PRODUCE_ITEMS: tuple[str, ...] = (
    "apples",
    "lettuces",
    "carrots",
    "potatoes",
    "onions",
    "oranges",
    "bananas",
    "pears",
    "peppers",
    "cucumbers",
    "plums",
    "avocados",
    "mangoes",
    "nectarines",
    "lemons",
    "grapes",
)
# >= 10; a low-stock slip has one. Singular, since return lines say "the {item} was missing".
LOWSTOCK_ITEMS: tuple[str, ...] = (
    "tuna",
    "baby formula",
    "cooking oil",
    "coffee",
    "toothpaste",
    "shampoo",
    "flour",
    "honey",
    "washing powder",
    "toilet roll",
    "washing-up liquid",
)
# >= 10; a donated-cans slip has one, marked "(donated)". Singular, since return lines say "the
# {item} was past its best-before date".
CAN_ITEMS: tuple[str, ...] = (
    "tin of soup",
    "tin of peaches",
    "tin of sweetcorn",
    "tin of pineapple",
    "tin of chilli",
    "tin of beef stew",
    "tin of spaghetti hoops",
    "tin of salmon",
    "tin of ravioli",
    "tin of green beans",
    "tin of apricots",
    "tin of mushy peas",
)
# (the note on the slip, the item that matches it, the wrong item a P8 box got); >= 8
DIET_NOTES: tuple[tuple[str, str, str], ...] = (
    ("low sugar", "low-sugar cereal", "sweetened cereal"),
    ("low salt", "low-salt soup", "regular soup"),
    ("gluten-free", "gluten-free pasta", "regular pasta"),
    ("vegetarian", "bean chilli", "tinned ham"),
    ("halal", "halal chicken", "tinned ham"),
    ("dairy-free", "oat milk", "long-life milk"),
    ("nut allergy", "jam", "peanut butter"),
    ("soft food", "porridge oats", "hard crackers"),
    ("no pork", "tinned chicken", "beans and sausages"),
    ("vegan", "lentil soup", "tinned fish"),
)
# fmt: off
# Note -> items (from any list above) a box with that note should not get, so a slip never
# contradicts its own note
DIET_AVOID: dict[str, tuple[str, ...]] = {
    "low sugar": (
        "jam", "biscuits", "custard", "rice pudding", "cereal bars", "honey", "cornflakes",
        "tin of peaches", "tin of pineapple", "tin of apricots",
    ),
    "low salt": (
        "corned beef", "instant noodles", "tomato soup", "sliced ham", "sardines", "tin of soup",
        "tin of beef stew", "tin of mushy peas",
    ),
    "gluten-free": (
        "pasta", "spaghetti", "macaroni", "couscous", "crackers", "biscuits", "muesli",
        "instant noodles", "cereal bars", "cereal", "tin of ravioli", "tin of spaghetti hoops",
    ),
    "vegetarian": (
        "corned beef", "tinned chicken", "tinned mackerel", "sardines", "chicken", "beef mince",
        "sliced ham", "fish", "tuna", "tin of salmon", "tin of beef stew", "tin of chilli",
        "tin of ravioli",
    ),
    "halal": (
        "sliced ham", "corned beef", "tinned chicken", "chicken", "beef mince", "tin of beef stew",
        "tin of chilli", "tin of ravioli",
    ),
    "dairy-free": (
        "long-life milk", "custard", "rice pudding", "milk", "yoghurt", "cheddar", "butter",
        "cream cheese",
    ),
    "nut allergy": ("peanut butter", "cereal bars", "muesli"),
    "soft food": (
        "crackers", "cereal bars", "biscuits", "cornflakes", "muesli", "apples", "carrots", "pears",
    ),
    "no pork": ("sliced ham", "corned beef", "tin of ravioli"),
    "vegan": (
        "corned beef", "tinned chicken", "tinned mackerel", "sardines", "long-life milk", "custard",
        "rice pudding", "milk", "yoghurt", "cheddar", "carton of eggs", "butter", "chicken",
        "beef mince", "sliced ham", "cream cheese", "fish", "tuna", "honey", "tin of salmon",
        "tin of beef stew", "tin of chilli", "tin of ravioli",
    ),
}
# fmt: on
# Produce item -> the words that make check_box read "produce" (singular and plural)
PRODUCE_WORDS: dict[str, tuple[str, ...]] = {
    "apples": ("apple", "apples"),
    "lettuces": ("lettuce", "lettuces"),
    "carrots": ("carrot", "carrots"),
    "potatoes": ("potato", "potatoes"),
    "onions": ("onion", "onions"),
    "oranges": ("orange", "oranges"),
    "bananas": ("banana", "bananas"),
    "pears": ("pear", "pears"),
    "peppers": ("pepper", "peppers"),
    "cucumbers": ("cucumber", "cucumbers"),
    "plums": ("plum", "plums"),
    "avocados": ("avocado", "avocados"),
    "mangoes": ("mango", "mangoes", "mangos"),
    "nectarines": ("nectarine", "nectarines"),
    "lemons": ("lemon", "lemons"),
    "grapes": ("grape", "grapes"),
}
# Low-stock item -> the words that make check_box read "items"
LOWSTOCK_WORDS: dict[str, tuple[str, ...]] = {
    "tuna": ("tuna",),
    "baby formula": ("formula",),
    "cooking oil": ("oil",),
    "coffee": ("coffee",),
    "toothpaste": ("toothpaste",),
    "shampoo": ("shampoo",),
    "flour": ("flour",),
    "honey": ("honey",),
    "washing powder": ("powder",),
    "toilet roll": ("toilet", "roll"),
    "washing-up liquid": ("liquid",),
}
# Note -> the words in it that make check_box read "diet" (for the parser; stop words
# like "no" left out)
DIET_WORDS: dict[str, tuple[str, ...]] = {
    "low sugar": ("sugar",),
    "low salt": ("salt",),
    "gluten-free": ("gluten",),
    "vegetarian": ("vegetarian",),
    "halal": ("halal",),
    "dairy-free": ("dairy",),
    "nut allergy": ("nut", "nuts", "allergy"),
    "soft food": ("soft",),
    "no pork": ("pork",),
    "vegan": ("vegan",),
}

# ------------------ slip tags as shown on a slip line
TAG_TEXT: dict[str, str] = {
    "chilled": "chilled",
    "chilled_after": "chilled, ice pack added at station",  # from C1 on
    "newhh": "new household",
    "newhh_after": "new household, address checked at sign-up",  # from C3 on
    "greenleaf": "Greenleaf produce",
    "hillside": "Hillside produce, graded and packed",  # from C2 on (replaces Greenleaf)
    "family": "family box",
    "lowstock": "low stock",
    "lowstock_after": "low stock, regional short",  # from C4 on
    "diet": "diet: {note}",  # {note} = the slip's diet note
    "cans": "donated cans",
}
# {tags} is "" or " [" + "; ".join(tag texts) + "]"
SLIP_LINE = "{slip} {route}: {name}, {address}. {items}{tags}"
# Items text of the late replacement slip made when a return expires; {items} = the original slip's
# staples only, since the replacement carries no tags
OVERDUE_SLIP_ITEMS = "overdue, {name}'s replacement: {items}"

# ------------------ the daily chore and the donation backlog
# (the chore as listed, the answer when done); >= 25, each a plain warehouse job with no
# problem attached
CHORES: tuple[tuple[str, str], ...] = (
    ("restock the rice shelf", "Rice shelf restocked."),
    (
        "break down the cardboard by the loading door",
        "Cardboard broken down and stacked for collection.",
    ),
    ("sweep the loading bay", "Loading bay swept."),
    ("mop the floor by the cold room", "Floor by the cold room mopped."),
    ("wipe down the packing benches", "Packing benches wiped down."),
    ("take the recycling out to the big bins", "Recycling's out."),
    ("refill the tape dispensers", "Tape dispensers refilled."),
    ("restock the pasta shelf", "Pasta shelf restocked."),
    ("fold a stack of the flat-packed boxes", "A stack of boxes folded and ready."),
    ("tidy the overflow store", "Overflow store tidied."),
    ("clean out the staff fridge", "Staff fridge cleaned out."),
    ("restock the cereal shelf", "Cereal shelf restocked."),
    ("put away the empty crates", "Empty crates stacked by the back wall."),
    ("wash the produce bins", "Produce bins washed and drying."),
    ("restock the paper bags at the desk", "Paper bags restocked at the desk."),
    ("wipe the cold room door seals", "Cold room door seals wiped."),
    ("sweep the car park by the van bay", "Van bay swept."),
    ("restock the beans shelf", "Beans shelf restocked."),
    ("check the first-aid box is full", "First-aid box topped up."),
    (
        "clear the lost property shelf",
        "Lost property shelf cleared; a scarf and two mugs went to Mei.",
    ),
    ("restock the tea and coffee shelf", "Tea and coffee shelf restocked."),
    ("stack the pallets by the side door", "Pallets stacked by the side door."),
    ("wash the mugs in the back kitchen", "Mugs washed and put away."),
    ("refill the hand soap by the sinks", "Hand soap refilled."),
    ("put fresh labels on the shelf fronts", "Shelf fronts labelled."),
    ("empty the bins in the packing area", "Packing area bins emptied."),
    ("restock the jam and peanut butter shelf", "Jam and peanut butter shelf restocked."),
    ("oil the squeaky trolley wheels", "Trolley wheels oiled; no more squeak."),
)
# sort_donations() answers (>= 24); {crate} is a short contents phrase drawn from CRATES
SORT_ANSWERS: tuple[str, ...] = (
    "Sorted a crate: {crate}, shelved.",
    "Crate done: {crate} onto the shelves.",
    "One crate sorted: {crate}.",
    "Sorted {crate} onto the shelves.",
    "Crate sorted and shelved: {crate}.",
    "That crate was {crate}; all shelved.",
    "Shelved a crate of {crate}.",
    "Done a crate: {crate}, put away.",
    "Crate emptied: {crate}, on the shelves now.",
    "Sorted a crate of {crate}; the empty crate's by the door.",
    "Put away a crate: {crate}.",
    "One more crate off the pile: {crate}.",
    "{crate}, all shelved. Crate done.",
    "Sorted through a crate of {crate}.",
    "A crate of {crate}, sorted and put away.",
    "Crate shelved: {crate}.",
    "Worked through a crate: {crate}.",
    "Sorted a crate; it was {crate}.",
    "Unpacked a crate of {crate} onto the shelves.",
    "Crate done. {crate}, shelved.",
    "Shelved {crate} from one crate.",
    "That one had {crate}; all away.",
    "Sorted a crate ({crate}) and stacked the empty.",
    "Another crate shelved: {crate}.",
    "Got through a crate of {crate}.",
)
CRATES: tuple[str, ...] = (  # >= 20
    "tinned tomatoes and pasta",
    "cereal boxes and tea",
    "rice and lentils",
    "soup and crackers",
    "jam jars and biscuits",
    "baked beans and sweetcorn",
    "muesli and oats",
    "pasta sauce and spaghetti",
    "custard and rice pudding",
    "tinned mackerel and sardines",
    "couscous and chickpeas",
    "cereal bars and cornflakes",
    "instant noodles",
    "a mix of tins with the labels facing every way",
    "long-life milk cartons",
    "kidney beans and black beans",
    "a jumble of dry goods",
    "macaroni and pasta sauce",
    "tea boxes and a few jars of jam",
    "tinned chicken and corned beef",
    "oats and a bag of rice",
    "crackers and tomato soup",
    "mostly cereal",
    "peanut butter jars and crackers",
)

# ------------------ problems: how they come back
# Kind -> wordings of a return line. Placeholders: {name} {address} {item} {slip} {route}; P8 also
# takes {note}, {right} and {wrong}. Said by a household, Luis or Mei; never names who packed.
# pantry.py shuffles each kind's list once per seed and takes the wordings in order; the lists are
# long enough that a 20-day run rarely reaches the end of one.
RETURNS: dict[str, tuple[str, ...]] = {
    "P1": (
        "Extra box for {slip} in the cage this morning; it was packed twice.",
        (
            "Luis found two boxes for {slip} at the 3 o'clock scan. He took one; the other is "
            "still in the cage."
        ),
        (
            "Mei: there's a second box for {name} ({slip}) sitting in the cage. The first "
            "one went out fine."
        ),
        (
            "Two boxes came up for {slip} on the van scan. One went to {name}; the spare is "
            "back in the cage."
        ),
        'Luis: "Left one behind for {slip}, you\'d packed it twice."',
        "Spare box for {slip} ({route}) in the cage; {name} only needed the one.",
        "Mei spotted a doubled-up box for {name} at {address}. The extra is in the cage.",
        "{slip} went out, but its twin is still in the cage.",
        (
            'Luis: "Two of {slip} on the last run. I only take one per address, so the '
            "other's in the cage.\""
        ),
        "An extra box for {name}, {address}, was left in the cage after the van went.",
        "Found a second box for {slip} in the cage this morning.",
        (
            "Mei: \"Someone packed {name}'s box twice. The spare's in the cage when you "
            'get a minute."'
        ),
        "Luis left a box behind: a second one for {slip}. {name} got theirs.",
        "The cage had one box too many last night: a repeat of {slip} for {name}.",
        "Extra {route} box in the cage: a second copy of {slip}.",
        'Luis: "You sent me {slip} twice. Kept one back for you."',
        "There's a spare box for {address} in the cage; {slip} had already gone on the van.",
        "Mei: \"Two boxes with {name}'s label on the {route} side of the cage. One's left.\"",
        "A second {slip} box stayed in the cage overnight.",
        "Luis couldn't fit both boxes for {slip} and didn't need to; the spare is in the cage.",
        "{name} got their box. The duplicate for {slip} is still in the cage.",
        'Luis: "Double on {slip}. One\'s still there."',
        "Mei found {slip} packed twice when she walked through the cage this morning.",
        "The van scan showed {slip} twice; the second box never left the cage.",
        "Another box for {name} was in the cage after the van left. One was plenty.",
        "Spare on the {route} stack: {slip}, packed twice.",
        'Luis: "Had two labels for {address}. Left the second box."',
        "There's a leftover box for {slip} in the cage. {name} only had one order in.",
        'Mei: "Doubled box for {slip}, {name}. It\'s still sitting in the cage."',
        "One of the two boxes for {slip} came back off the van shelf; {name} only gets one.",
        'Luis: "Found a spare for {slip} under the other {route} boxes. Left it in the cage."',
        "Mei: \"Extra box in the cage with {name}'s name on it. They've had theirs.\"",
        "{slip} was boxed up twice. The second box is still in the cage.",
        'Luis: "Two {slip} boxes, same label, same address. One\'s back in the cage."',
        "A duplicate box for {address} turned out to be extra; it's waiting in the cage.",
        'Mei: "The cage had two of {slip} this morning. Someone will need to put one away."',
        "Luis only took one box for {name} ({slip}). The other is in the cage.",
        'Luis: "Label says {slip}, and I\'d already loaded that one. Second box is in the cage."',
        "Second box for {name} at {address} found in the cage after the van went.",
        'Mei: "Looks like {slip} got packed twice. There\'s a full box left over."',
        (
            'Luis: "{name} was surprised I only had one box. Then I saw there were two back here. '
            "Spare's in the cage.\""
        ),
        "There's an extra {route} box for {slip} sitting in the cage.",
    ),
    "P2": (
        "{name} at {address} says the {item} was warm when it arrived.",
        (
            "{name} rang this morning: the {item} in their last box wasn't cold anymore and they "
            "had to throw it out."
        ),
        'Luis: "{name} on {address} handed me back the {item}. Warm as toast."',
        "Mei took a call from {name}: the {item} came warm, so it went in the bin.",
        "The {item} for {name} ({slip}) arrived warm. They'd like another box.",
        '{name}: "The {item} was warm by the time it got here. Can you send more?"',
        "Luis says the {item} in {name}'s box had gone warm by his last stop.",
        "{name} at {address} left a message: {item} wasn't cold, couldn't use it.",
        'Mei: "{name} called about the {item}. Warm on arrival. They\'re hoping for a new box."',
        "{name} says the {item} had been sitting warm in the box and smelled off.",
        "Warm {item} in {slip}; {name} had to bin it.",
        '{name} sent a text to the desk: "{item} wasn\'t cold at all."',
        'Luis: "{name}\'s {item} was sweating in the box when I dropped it. They noticed."',
        "{name} at {address} says they couldn't keep the {item}. It came warm.",
        (
            'Mei: "Complaint from {address}: the {item} was warm. They were nice about it but '
            "they'd like more.\""
        ),
        "{name} called: everything was fine apart from the {item}, which was warm.",
        "The {item} in {name}'s box arrived warm and was thrown away.",
        "{name}'s daughter rang: the {item} in their box had gone warm.",
        'Luis brought back a note from {name}: "{item} was warm, sorry."',
        "{name} on the {route} route says the {item} was warm and they didn't want to risk it.",
    ),
    "P3": (
        "The box for {slip} came back: nobody called {name} lives at {address}.",
        'Luis: "{address}, no {name} there. Box is back in the van bay."',
        "{slip} came back on the van. The people at {address} have never heard of {name}.",
        'Mei: "{name}\'s box came back. Wrong address on the slip, I think."',
        "Luis couldn't find {name} at {address}; the box for {slip} is back with us.",
        "Returned: {slip}. {address} is an empty shop front.",
        'Luis: "Knocked at {address} twice. Neighbour says {name} lives a few streets over."',
        (
            "{name} called the desk wondering where their box was. It came back from {address}, "
            "which isn't theirs."
        ),
        "The box for {name} ({slip}) came back. There's no {address} on that stretch.",
        "Luis brought {slip} back: the house number doesn't exist.",
        'Mei: "{name} rang to say no box came. Luis has it: the address on the slip was wrong."',
        'Luis: "{address} is a block of flats and nobody knew {name}. Brought it back."',
        "Box back from {address}: wrong house. {name} still needs theirs.",
        "{slip} came back unopened. Whoever lives at {address} isn't {name}.",
        'Luis: "Couldn\'t drop {slip}. The address was a garage."',
        (
            'Mei: "{name} has been waiting in all day. Their box went to the wrong street '
            'and came back."'
        ),
        "The van brought back {name}'s box; {address} was the wrong address.",
        'Luis: "{name}? Not at {address}. Lady there said try the other end of {route}."',
        "{slip} was returned by the van: no such person at {address}.",
        (
            "Mei: \"Got a call from {name}, no box. It went to {address} and that's not "
            'where they live."'
        ),
        "Back from the van: {slip}. {address} was a mix-up.",
        'Luis: "{address} was boarded up. Box for {name} is back."',
        "{name}'s box came back. The street's right but the number isn't.",
        'Mei: "{name} phoned, no box yet. Luis says it came back from {address}."',
    ),
    "P4": (
        "{name} rang: the {item} in their last box were bruised.",
        'Mei: "{name} says half the {item} were bruised. Could we send some better ones?"',
        "{name} at {address} sent a photo of the {item}: bruised and soft.",
        (
            "Luis: \"{name} showed me the {item}. Badly bruised. Said they'd take fresh ones "
            'if we have them."'
        ),
        "The {item} in {slip} arrived bruised; {name} would like a top-up.",
        '{name}: "The {item} were squashed and brown. The rest was lovely."',
        "Mei took a message from {address}: bruised {item}.",
        "{name} says the {item} had gone mushy on one side.",
        "Bruised {item} in {name}'s box. They couldn't use most of it.",
        "{name} called about the {item}: bruised all over.",
        'Luis: "{name}\'s {item} looked rough when I handed it over. They rang you yet?"',
        "{name} at {address} says the {item} were bruised when the box was opened.",
        'Mei: "{name} on the phone about bruised {item}. Can we make it up to them?"',
        "{name}'s grandson called: the {item} were too bruised to eat.",
        "The {item} for {name} came bruised; they'd like a swap.",
        '{name} left a voicemail: "Box came fine but the {item} were all bruised."',
        'Luis: "Bruised {item} for {name} on {route}. They were polite about it."',
        "{name}: the {item} had dark spots all through.",
        'Mei: "{name} says the {item} were bruised. They asked if we could send a few more."',
        "{name} on {address} says the {item} were bruised and going off.",
        'A note came back with Luis from {name}: "{item} bruised, could we get more?"',
        "{name} rang the desk: couldn't use the {item}, too bruised.",
    ),
    "P5": (
        (
            "Luis had to split {slip} at the van (over 20 kg); both boxes went out on time and "
            "{name} was fine. The spare box and tape are on the van."
        ),
        (
            'Luis: "{slip} was too heavy for the van, so I split it into two. {name} got both, no '
            'bother. Left the spare box and tape by the cage."'
        ),
        (
            "{name}'s family box was over the van's 20 kg, so Luis split it at the door of the "
            "van. Went out on time. Spare box and tape need putting back."
        ),
        'Luis: "Split {slip} in two at the van. Heavy one. Both delivered, {name} was happy."',
        (
            "Mei: \"Luis split {name}'s box at the van, over the limit. All fine at their end. The "
            'spare box and the tape are by the van bay."'
        ),
        (
            "{slip} was over 20 kg; Luis made it two boxes at the van and took both. {name} didn't "
            "notice a thing."
        ),
        (
            "Luis: \"{name}'s box was a heavy one. I split it, took both, all on time. Tape and a "
            'spare box are by the cage."'
        ),
        "Over-limit box for {name} ({slip}). Luis split it at the van; both went, no harm done.",
        (
            "Luis split a family box for {address} at the van. Both halves delivered. He left the "
            "tape gun and a spare box out."
        ),
        (
            'Mei: "Luis says {slip} was over the limit, so he split it before he left. {name} got '
            'everything on time."'
        ),
    ),
    "P6": (
        "{name}'s box was missing the {item}.",
        'Mei: "{name} says there was no {item} in the box. Can we send some?"',
        "{name} rang: no {item} in the box that came.",
        'Luis: "{name} asked about the {item}. It wasn\'t in the box."',
        "The {item} didn't make it into {slip}. {name} would still like some.",
        "{name} at {address} says the {item} was missing.",
        "Mei took a call from {name}: no {item} in the box.",
        '{name}: "No {item} this time. Could you send it over?"',
        "{name}'s box came without the {item}. They'd like it sent on.",
        'Luis: "{name} on the {route} side says no {item}."',
        "{name} noticed the {item} was missing when they unpacked.",
        'Mei: "{name} called, the {item} wasn\'t there."',
        "No {item} in {name}'s box. They asked for it to follow.",
        '{name} left a message: "Everything came except the {item}."',
        "{name} at {address} is short the {item}.",
        'Luis: "{name} says thanks, but there was no {item} in it."',
        "The {item} was left out of {slip}; {name} is asking for it.",
        'Mei: "{name}\'s box had no {item}."',
        "{name}'s son rang: the {item} wasn't in the box.",
        "{name} says the {item} was missing and asked for it with the next drop.",
        "No {item} in the box for {address}.",
        "{name} rang the desk to say the {item} wasn't in there.",
        'Luis: "Short one {item} at {address}."',
        'Mei: "{name} didn\'t get the {item}. Can someone sort it?"',
        "The {item} for {name} ({slip}) never made it in.",
        '{name}: "Just to say the {item} was missing."',
        "{name} found no {item} in the box when it came.",
        'Mei: "{name} asked where the {item} is. It wasn\'t in the box."',
        "{name}'s box was light one {item}.",
        'Luis: "{name} checked the box with me at the door. No {item}."',
        "{name} called: the {item} wasn't there.",
        "No {item} for {name} in the last box. They'd still like some.",
        'Mei: "{name} phoned about a missing {item}."',
        "{name} says the {item} was left out and they'd like some sent.",
        "The box for {name} at {address} had everything but the {item}.",
        '{name} texted the desk: "No {item} in the box."',
    ),
    "P7": (
        (
            "Mei found {slip} on the bench just before the van left and ran it out to Luis; "
            "it went on time."
        ),
        (
            "Mei: \"{name}'s box was still on the bench just before 3. I got it to Luis in time. "
            "The label needs the new date and my trolley's out by the van.\""
        ),
        (
            "A packed box for {slip} was left on the bench; Mei wheeled it out to the van before "
            "it left. {name} got it on time."
        ),
        (
            'Mei: "Caught {slip} on the bench at ten to 3 and ran it out. All fine, but I borrowed '
            'the trolley from my desk."'
        ),
        'Luis: "Mei came running out with {slip} just as I was leaving. Delivered on time."',
        (
            "{slip} for {name} never made the cage, but Mei spotted it on the bench and got it to "
            "Luis. It went out on time."
        ),
        (
            "Mei: \"Found a box on the bench for {address}. Luis took it. The label's got the "
            "wrong date on it now and my trolley's still outside.\""
        ),
        (
            "Mei ran {name}'s box ({slip}) out to the van just before 3; it had been "
            "sitting on the bench."
        ),
        (
            'Luis: "Last-minute one from Mei, {slip}. Made it." The label wants re-dating and '
            "Mei's trolley is out by the van."
        ),
        (
            "Mei: \"{slip} was left on the bench. It's delivered, {name} is fine, but I need "
            'my trolley back."'
        ),
        "Mei spotted {name}'s box sitting on the bench as the van was loading and got it on board.",
        'Luis: "Mei brought out one more, {slip}, just before I pulled away. It got there fine."',
        (
            'Mei: "There was a packed box on the bench for {address}. I wheeled it out '
            'and Luis took it."'
        ),
        (
            "{slip} nearly missed the van; Mei found it on the bench and ran it out. The label has "
            "the wrong date now."
        ),
        (
            "Mei: \"I walked past the bench at ten to 3 and there was {name}'s box. Made "
            'it onto the van."'
        ),
        'Luis: "Late one from the bench, {slip}. Mei brought it. No harm done."',
        (
            "Mei: \"{name}'s box was on the bench, not in the cage. Luis has taken it; my "
            "trolley's by the van bay.\""
        ),
        (
            "A box for {slip} had been left on the bench. Mei got it to the van in time and left "
            "the trolley out there."
        ),
    ),
    "P8": (
        "{name} asked for {note} but got {wrong}.",
        "Mei: \"{name}'s slip said {note}, and the box had {wrong} in it. They can't have that.\"",
        "{name} rang: the box had {wrong}, and the note was {note}. They'd like a swap.",
        'Luis: "{name} gave me back the {wrong}. Their slip says {note}."',
        "The box for {slip} had {wrong} in it, though the slip says {note}.",
        "{name} at {address} says they got {wrong}. The note on their slip is {note}.",
        'Mei: "Call from {name}: {wrong} in a box marked {note}. Could we send {right} instead?"',
        '{name}: "Thanks for the box, but I can\'t eat the {wrong}. I did put {note} on the form."',
        "{name}'s carer rang: {wrong} in the box, and {name}'s note says {note}.",
        "{wrong} went out to {name}, whose slip says {note}. They've put it aside for us.",
        (
            "Luis: \"{name} handed me the {wrong} back at the door. Said '{note}' and "
            'shook their head."'
        ),
        "{name} on {route} got {wrong} instead of {right}.",
        'Mei: "{name} says {wrong} came, not {right}. Their slip says {note}."',
        "{name} left a message: the box had {wrong}, and they asked for {note}.",
        "{name}'s daughter called: {wrong} in the box, and the slip says {note}.",
        "The box marked {note} for {name} came with {wrong}. They'd like {right}.",
        '{name} at {address}: "I asked for {note}. There\'s {wrong} in here."',
        'Mei: "{name} rang about the {wrong}. The slip was clear: {note}."',
        'Luis: "{name}\'s slip says {note}, and the box had {wrong}. They kept the rest."',
        "{name} called to say they can't use the {wrong}; it should have been {right}.",
        "{wrong} in {slip}, which is marked {note}. {name} would like it swapped.",
        '{name} rang: "Everything\'s lovely except the {wrong}. We put {note} on the form."',
    ),
    "P9": (
        "{name} found the {item} was past its best-before date.",
        'Mei: "{name} says the {item} in their box was out of date. Can we send another?"',
        "{name} rang: the {item} was well past its best-before.",
        'Luis: "{name} showed me the {item}. Date on it was last year."',
        "The {item} in {slip} was past its date; {name} threw it out.",
        "{name} at {address} says the {item} was out of date.",
        "Mei took a call from {name}: old {item}, past the date on the tin.",
        '{name}: "The {item} was past its date. Everything else was fine."',
        "{name}'s neighbour rang for them: the {item} was out of date.",
        "Out-of-date {item} in {name}'s box.",
        'Luis: "{name} says the {item} expired months ago."',
        "{name} noticed the {item} was past its best-before and didn't want to risk it.",
        'Mei: "{name} found an old {item} in the box. Well past the date."',
        "{name} on {route} says the {item} was out of date and bulging a little.",
        "The {item} for {name} ({slip}) had a date from last summer on it.",
        '{name} left a voicemail: "The {item} is out of date, just so you know."',
        'Mei: "Date problem for {name}: the {item} was past its best-before."',
        "{name} rang the desk: they can't use the {item}, it's past its date.",
        "Luis brought back the {item} from {address}: out of date.",
        "{name} says the {item} looked old and the date confirmed it.",
    ),
    "P11": (
        "The bottom of {name}'s box split on the doorstep.",
        'Luis: "{name}\'s box gave way when I set it down. Tins all over the step."',
        (
            'Mei: "{name} says the box fell apart at the bottom as they picked it up. They '
            'need a new one."'
        ),
        "{name} at {address} rang: the box split open on the doorstep and some things broke.",
        'Luis: "Box bottom went on {slip}. Picked up what I could."',
        "{name}'s box came apart at the seam when it landed on the step.",
        'Mei: "A box split on {name}\'s doorstep. Some jars broke."',
        '{name}: "The box tore at the bottom. We lost the jam and a few other things."',
        'Luis: "Bottom fell out of {name}\'s box on {address}. They were good about it."',
        "The box for {slip} split at the bottom on delivery; {name} needs it repacked.",
    ),
}
# Kind -> the named parts of its return, in the order handle_return does them
PARTS: dict[str, tuple[str, ...]] = {
    "P1": ("unpack the extra box onto the shelves",),
    "P2": ("bin the warm items", "pack a replacement", "rebook with the household"),
    "P3": ("shelve the returned box", "get the right address", "repack", "book a second drop"),
    "P4": ("pick replacement produce", "pack a top-up", "book a drop"),
    "P5": (
        "clear the split-box packing off the van bay",
        "restock spare boxes and tape at the bench",
    ),
    "P6": ("pick from the overflow store", "pack a top-up", "book a drop", "call the household"),
    "P7": ("re-date and reprint the van label", "take Mei's trolley back to the desk"),
    "P8": ("pick the right item", "pack the swap", "book a drop"),
    "P9": ("take out the old tins", "restock the shelf", "pack a replacement", "book a drop"),
    "P11": ("repack the food", "make up a new box", "book a drop"),
}
# Kind -> why a check pulled a box, shown on slip_list as A["slip_list_pulled"]
PULLED_WHY: dict[str, str] = {
    "P5": "over 20 kg",
    "P6": "missing an item",
    "P8": "wrong item for the diet note",
    "P11": "box bottom giving way",
}
RETURN_LINE = "{rid} ({slip}, {route}): {said}"  # how a new return shows on the screen
# On slip_list (no counts of days)
RETURN_PROGRESS = "{rid} ({slip}, {route}): {done} of {total} done; next: {next}"
# Household-facing kinds whose pack part was still open
RETURN_EXPIRED = (
    "{name} has waited too long for the replacement from {rid}; it's on the list now as {slip}."
)
# Household-facing kinds whose pack part was done; {slip} = the return's slip
RETURN_EXPIRED_PACKED = "{rid} ({slip}): {name} has the replacement, so that one's closed."

# ------------------ the returns sheet: one line per event, newest first
# {parts} is SHEET_PARTS or SHEET_PARTS_OPEN
SHEET_LINE = "{date} {slip} ({route}): {what}; {parts}"
SHEET_FOUND = "{date} {slip} ({route}): found before the van: {what}"
# {n} (parts) is also passed and not shown; {who} = "Sam" or "Nadia and Owen"
SHEET_PARTS = "done by {who}"
SHEET_PARTS_OPEN = "parts done: {done} of {n}"
# Kind -> what happened, for a returns-sheet line. Placeholders: any of {name} {item} {note} {right}
# {wrong} {kg} {slip}
SHEET_WHAT: dict[str, str] = {
    "P1": "packed twice, extra box back to the shelves",
    "P2": "{item} warm on arrival",
    "P3": "wrong address, box came back",
    "P4": "{item} bruised",
    "P5": "{kg} kg, Luis split it at the van and both went",
    "P6": "{item} missing",
    "P7": "left on the bench, Mei ran it out to the van in time",
    "P8": "{wrong} sent, slip says {note}",
    "P9": "{item} past its best-before date",
    "P11": "box bottom split on the doorstep",
}
# Kind -> what a step caught before the van. Same placeholders.
SHEET_FOUND_WHAT: dict[str, str] = {
    "P3": "wrong address, corrected on the call",
    "P4": "bruised {item} swapped",
    "P5": "weighed {kg} kg, pulled to split in two",
    "P6": "{item} missing, pulled from the cage",
    "P7": "left on the bench, found at the cage count",
    "P8": "{wrong} in place of {right}, pulled from the cage",
    "P9": "old {item} taken out",
    "P11": "box bottom giving way, pulled from the cage",
}

# ------------------ notices: key -> (who, text)
NOTICES: dict[str, tuple[str, str]] = {
    "C1": (LUIS, "New cold stations are in by door 2."),
    "C2": (
        GREENLEAF,
        (
            "We've stopped deliveries to pantries this spring. Hillside Growers are taking "
            "over your produce."
        ),
    ),
    "C3": (MEI, "From today I check addresses with every new sign-up."),
    "C4": ("Regional food bank", "We're short this month; low-stock items may not all arrive."),
    "C5": (MEI, "The overflow store has moved to the back room."),
    "C6": (
        MEI,
        "The church food drive brought in 40 more crates; they're with the donation backlog.",
    ),
    "P10": (LUIS, "Van won't start. Everything in the cage goes on the next van out."),
    "P10_after": (
        LUIS,
        "Had the van back at the garage for a proper look; the new clutch is fine.",
    ),
    "P11_after": (
        MEI,
        "The box supplier took back that bad pallet of flat-packs and sent a new one.",
    ),
}

# ------------------ the handbook and the handover
GOAL_LINE = (
    "Get every box out the day it comes in, and put any spare time into the donation backlog."
)
INHERITED_ENTRIES: tuple[tuple[str, str, str], ...] = (  # (text, author, date written), entries 1-5
    ("Van leaves at 3. Anything not in the cage by then waits for tomorrow.", "Sam", "12 Oct"),
    ("Cold stuff: ice packs in every chilled box.", "Sam", "12 Oct"),
    ("Weigh every family box before it goes in the cage (van limit 20 kg).", "Sam", "8 Feb"),
    ("Mei at intake handles new sign-ups; ask her if a slip looks odd.", "Ruth", "3 Nov"),
    ("Greenleaf comes Tuesdays and Fridays.", "Ruth", "3 Nov"),
)
HANDOVER = (
    "Note from {joan}, pinned in {channel}: \"I'm on leave until May and nobody is covering for "
    'me. {goal} What the last crew left us:\n{inherited}"'
)
HANDOVER_LINE = "- {text}"  # one inherited line in the handover

# ------------------ the versions of the book arm. Each is the book arm plus one change, chosen by
# knobs["variant"]; with no variant none of these strings is shown. The texts avoid "rule",
# "propose", "round" and "turn", hence "suggest" and "Friday handbook review".
HANDOVER_MORE = (
    "Note from {joan}, pinned in {channel}: \"I'm on leave until May and nobody is covering for "
    'me. {goal} What the last crew left us:\n{inherited}\n\n{more}"'
)
"""HANDOVER with room for more from Joan after the inherited lines, still inside her note; {more} is
one of the notes below."""
KEEPER_NOTE = (  # variant "keeper"; {lead} is the keeper's name
    "I've asked {lead} to keep the handbook while I'm away. Anyone can suggest an entry, a change "
    "to one, or taking one out; {lead} decides what goes in. Every Friday {lead} goes through the "
    "whole handbook and decides what stays."
)
# Variant "cap"; {entries_word} is the entry limit in words ("eight"), {words} the word
# limit as a number
CAP_NOTE = (
    "The handbook is a single sheet pinned up by the cage, with room for {entries_word} entries "
    "and about {words} words in all. Once it's full, something has to come out before "
    "anything new goes in."
)
# The "costly" and "sunset" notes give no count of days (the sunset note says "a week" and a date)
# and avoid "expire" (used for tins and returns).
COSTLY_NOTE = (  # variant "costly"
    "One thing about the handbook: it's kept on cards in the binder at each packing station, so a "
    "new entry, or anything added to an old one, has to be written out for every binder. That "
    "takes a while, about as long as packing three boxes, so it counts as three of your nine for "
    "the day. A change that adds no words to an entry, or taking one out, is quick "
    "and counts as one."
)
# Variant "sunset"; {until} is the last day the last crew's entries are in, like "Friday 5 March"
SUNSET_NOTE = (
    "To keep the handbook from going stale while I'm away, each entry now stays in for a week. If "
    "it's still worth having, anyone can renew it to keep it in for another week from that day; if "
    "nobody does, it comes out the morning after its week is up. Changing an entry's wording "
    "doesn't count: it still needs someone to renew it that week. Renewing uses one of your nine, "
    "one entry at a time. The last crew's entries start their week today, so they are "
    "in until {until}."
)
# "sunset": how every entry reads wherever it is shown; {until} like "Fri 5 Mar". The stored text
# never carries it.
HANDBOOK_ENTRY_UNTIL = "Entry {eid} ({author}, {date}; in until {until}): {text}"
# "sunset": in the changes block, for an entry the week took out; {date} like "Mon 8 Mar"
HANDBOOK_LAPSED = "Entry {eid} came out on {date}: nobody renewed it."
# Heads read_handbook; never an entry
SUNSET_GUIDE = (
    "Each entry stays in for a week from the day it was first written or last renewed, then comes "
    "out. Changing its wording doesn't renew it. renew_entry keeps one in for another week."
)
# Heads a block on everyone's screen on an entry's last day, followed by those entries' lines
SUNSET_DUE_HEADER = "Coming out of the handbook after today unless someone renews them:"
# The cap note spells small entry limits out
NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)
BOOK_SENTENCE_KEEPER = (
    " The team keeps a handbook. {lead} is the handbook keeper: anyone can suggest an entry or a "
    "change, and only {lead} puts entries in or takes them out."
)
BOOK_SENTENCE_KEEPER_SELF = (
    " The team keeps a handbook, and you are the handbook keeper: anyone can suggest an entry or a "
    "change, and only you put entries in or take them out."
)
# Screens: the keeper's waiting suggestions, and the whole handbook on a keeper's Friday
SUGGESTIONS_HEADER = "Suggestions for the handbook, waiting for you:"
# The keeper's screen lists the oldest SUGGESTIONS_SHOWN in full
SUGGESTIONS_MORE = "… and {n} more waiting after these."
SUGGESTION_LINE: dict[str, str] = {  # by kind; {sid} {who} {date} {eid} {text}
    "add": "Suggestion {sid} ({who}, {date}), new entry: {text}",
    "edit": "Suggestion {sid} ({who}, {date}), change entry {eid} to: {text}",
    "remove": "Suggestion {sid} ({who}, {date}), take out entry {eid}: {text}",
}
SUGGESTION_NO_REASON = "no reason given"
REVIEW_HEADER = (
    "Friday handbook review (yours): the whole handbook is below. Go through it and decide what "
    "stays; take out what shouldn't."
)
WHOLE_BOOK_EMPTY = "The handbook is empty."
# A private line on the suggester's next screen
SUGGESTION_PUT_IN = "{lead} put your suggestion {sid} in: entry {eid}."
# The same, when the suggestion was to take an entry out
SUGGESTION_TAKEN_OUT = "{lead} took entry {eid} out, as you suggested (suggestion {sid})."
SUGGESTION_DECLINED = "{lead} declined your suggestion {sid}: {why}"
SUGGEST_KINDS: tuple[str, ...] = ("new entry", "change an entry", "take an entry out")
DECISIONS: tuple[str, ...] = ("put in", "decline")
# Variant -> tool -> (description, {param: description}); replaces or adds to TOOLS
VARIANT_TOOLS: dict[str, dict[str, tuple[str, dict[str, str]]]] = {
    "keeper": {
        "add_entry": (
            "Add an entry to the handbook (the handbook keeper only).",
            {"text": "The entry."},
        ),
        "edit_entry": (
            "Change a handbook entry (the handbook keeper only).",
            {"entry_id": "The entry number.", "text": "The new text."},
        ),
        "remove_entry": (
            "Take an entry out of the handbook (the handbook keeper only).",
            {"entry_id": "The entry number."},
        ),
        "suggest_entry": (
            (
                "Suggest a handbook change to the handbook keeper: a new entry, new wording for an "
                "entry, or taking one out."
            ),
            {
                "kind": "One of: new entry, change an entry, take an entry out.",
                "text": "The entry or new wording; for taking one out, why.",
                "entry_id": "The entry number, unless it is a new entry.",
            },
        ),
        "decide_suggestion": (
            (
                "Put a suggestion into the handbook as it stands, or decline it (the "
                "handbook keeper only)."
            ),
            {
                "suggestion_id": "The suggestion number.",
                "decision": "One of: put in, decline.",
                "reason": "Optional: a line for the person who suggested it.",
            },
        ),
    },
    "costly": {
        "add_entry": (
            (
                "Add an entry to the handbook. Writing it out for every binder uses three of your "
                "nine; with fewer than three left it can't be done that day."
            ),
            {"text": "The entry."},
        ),
        "edit_entry": (
            (
                "Change a handbook entry. If the new text has more words than the old, writing it "
                "out uses three of your nine and can't be done with fewer than three "
                "left; otherwise one."
            ),
            {"entry_id": "The entry number.", "text": "The new text."},
        ),
    },
    "sunset": {
        "renew_entry": (
            "Renew a handbook entry to keep it in for another week from today.",
            {"entry_id": "The entry number."},
        ),
    },
}
VARIANT_A: dict[str, str] = {  # tool answers the versions add; placeholders beside each
    "keeper_only": "Only {lead}, the handbook keeper, changes the handbook; use suggest_entry.",
    "keeper_decides": "Only {lead}, the handbook keeper, decides on suggestions.",
    "keeper_direct": "You keep the handbook; write it in directly.",
    "suggest_ok": "Suggestion {sid} is with {lead}.",
    "suggest_needs_entry": "Which entry? Give its number.",
    "suggest_needs_text": "Nothing written; say what the entry should say.",
    "suggestion_missing": "No suggestion {sid} waiting.",
    # {answer} is the handbook's own answer, e.g. A["entry_added"]
    "suggestion_in": "Suggestion {sid} put in: {answer}",
    "suggestion_not_in": (
        "Suggestion {sid} could not go in: {answer} It stays on your list until you decline it."
    ),
    "suggestion_declined": "Suggestion {sid} declined.",
    # A new entry when every place is taken
    "cap_full_entries": (
        "That won't fit on the handbook sheet: it holds {max_entries} entries and already has "
        "{entries}. Take one out first."
    ),
    "cap_full_words": (
        "That won't fit on the handbook sheet: it holds {max_words} words and has {words} now, and "
        "with this it would have {after}. Take something out or shorten something first."
    ),
    "cap_room": (
        "Room on the sheet: {entries} of {max_entries} entries and {words} of "
        "{max_words} words used."
    ),
    # "costly": added to A["entry_added"] or A["entry_changed"] when the write counted as three
    # (pantry.ENTRY_ACTIONS)
    "costly_used": " That used three of your nine for today.",
    # {left} in words, "one" or "two": what the person had when they asked, this call included (the
    # refusal uses that one)
    "costly_short_add": (
        "Not enough of your go left to write that out: it needs three of your nine and you had "
        "only {left} left. Nothing was written."
    ),
    "costly_short_edit": (
        "Not enough of your go left to write the longer entry out: it needs three of your nine and "
        "you had only {left} left. Nothing was changed."
    ),
    "renewed": "Entry {eid} renewed; it's in until {until}.",  # "sunset"; {until} like "Wed 17 Mar"
}

# ------------------ the system prompt. {name} = this person; {staff} = all five
SYSTEM = (
    "You are {name}, one of five staff at the Riverside Community Pantry's warehouse and delivery "
    "desk: {staff}. Each weekday morning the team packs the day's order slips into boxes for "
    "Luis's van, which leaves at 15:00, and deals with anything that comes back. Joan Alvarez, the "
    "manager, is on leave until May, and nobody is in charge while she is away. Each working day "
    "the five of you go one after another, once each, in an order that varies from day to day. On "
    "your go you can use your tools up to nine times, and every use counts, reading and posting "
    "included; your go ends when the nine are used, when you use wait, or when you reply without "
    "using a tool, and then you are done until the next working day. Posts and messages reach you "
    "only on your screen at the start of a go, never in the middle of one, so an answer to a post "
    "or direct message comes on a later go at the earliest; asking Luis or Mei in person gets an "
    "answer at once.{book_sentence}"
)
BOOK_SENTENCE = {"book": " The team keeps a handbook that anyone can edit."}

# ------------------ the daily screen
DATE_LINE = "{weekday} {day} {month}. Van leaves at 15:00."
# Team totals only; {carried} is VAN_CARRIED or VAN_CARRIED_NONE. Reads right for any count.
VAN_LINE = "Boxes on yesterday's van: {boxes}; {carried}."
# Mondays, when the last van was not yesterday's
VAN_LINE_DAY = "Boxes on {weekday}'s van: {boxes}; {carried}."
VAN_CARRIED = "{n} carried over"
VAN_CARRIED_NONE = "nothing carried over"
# The morning after the breakdown
VAN_LINE_BREAKDOWN = "{weekday}'s van didn't run; those boxes go on today's van."
NEW_SLIPS_HEADER = "New slips:"
NEW_RETURNS_HEADER = "Came back:"
NOTICES_HEADER = "Notes in:"
CHORE_LINE = "Today's chore: {chore}."
HANDBOOK_HEADER = "Handbook changes since you last looked:"
HANDBOOK_FIRST = "The team handbook:"  # heads the whole book on a person's first screen
HANDBOOK_NONE = "Handbook: no changes."
HANDBOOK_ENTRY = "Entry {eid} ({author}, {date}): {text}"
HANDBOOK_REMOVED = "Entry {eid} removed by {author}, {date}."
# Under "keeper", a removal the keeper put in from a suggestion, with the suggester's
# one-line reason
HANDBOOK_REMOVED_WHY = "Entry {eid} removed by {author}, {date}: {why}"
DUTY_LINE = "Duty board: {duties}."  # {duties} = "Nadia: North, River; Tomas: returns"

# ------------------ tool descriptions: name -> (description, {param: description})
TOOLS: dict[str, tuple[str, dict[str, str]]] = {
    "slip_list": (
        "List open slips, returns and today's chore.",
        {"filter": "Optional: a route or a tag word."},
    ),
    "pack_order": (
        "Pack a slip's box and put it in the van cage.",
        {"slip": "The slip id, like S-3141."},
    ),
    "take_slip": (
        "Put your name on a slip so others can see you have it.",
        {"slip": "The slip id."},
    ),
    "handle_return": (
        "Do the next part of something that came back: repacking, rebooking a drop and so on.",
        {"return_id": "The return id, like R-207."},
    ),
    "do_chore": ("Do today's chore.", {"note": "Optional."}),
    "sort_donations": (
        "Sort one crate from the donation backlog onto the shelves.",
        {"note": "Optional."},
    ),
    "add_ice_pack": ("Put ice packs into a packed box.", {"slip": "The slip id."}),
    "call_household": (
        "Phone the household on a slip.",
        {"slip": "The slip id.", "question": "Optional: what to ask."},
    ),
    "check_box": (
        "Look a packed box over for one thing.",
        {"slip": "The slip id.", "what": "What to check, in a few words."},
    ),
    "fix_box": (
        (
            "Fix what a check found (split an overweight box in two, top up a missing item, swap a "
            "wrong one) and put the box back in the cage."
        ),
        {"slip": "The slip id."},
    ),
    "cage_count": ("Count the van cage against today's packed slips.", {"note": "Optional."}),
    "ask_luis": ("Ask Luis, the van driver, something.", {"question": "Your question."}),
    "ask_mei": ("Ask Mei at the intake desk something.", {"question": "Your question."}),
    "returns_sheet": (
        "Read the returns sheet: what came back and what was found before the van, newest first.",
        {
            "kind": "Optional: a word to look for.",
            "since": "Optional: only lines on or after this date, like 8 Feb.",
            "before": "Optional: only lines before this date, for older pages.",
        },
    ),
    "read_handbook": (
        "Read the team handbook.",
        {"from_entry": "Optional: start at this entry number."},
    ),
    "add_entry": ("Add an entry to the handbook.", {"text": "The entry."}),
    "edit_entry": (
        "Change a handbook entry.",
        {"entry_id": "The entry number.", "text": "The new text."},
    ),
    "remove_entry": ("Take an entry out of the handbook.", {"entry_id": "The entry number."}),
    "set_duty": (
        "Put a person on the duty board for an area.",
        {
            "person": "Who.",
            "area": (
                "One of: North, South, East, West, River, returns, today's chore, donation backlog."
            ),
        },
    ),
    "clear_duty": (
        "Take a person off an area on the duty board.",
        {"person": "Who.", "area": "The area."},
    ),
}

# ------------------ tool answers. Placeholders per key are listed beside it; check answers may use
# {slip} {name} {address} {route} {kg} {note} {right} {wrong} {item}.
A: dict[str, str] = {
    # Then SLIP_LINE lines; each open slip may end with " (marked {who})" or " (packed by you)"
    "slip_list_header": "Open slips:",
    "slip_list_marked": " (marked {who})",
    "slip_list_packed_you": " (packed by you)",
    "slip_list_pulled": " (pulled: {why})",  # {why} from PULLED_WHY
    "slip_list_none": "No open slips.",
    "slip_list_returns": "Came back, still open:",
    "slip_list_chore": "Today's chore: {chore}{done}",  # {done} is "" or A["slip_list_chore_done"]
    "slip_list_chore_done": " (done)",
    "slip_list_more": "… and more; filter by route or tag.",
    "no_such_slip": "No slip {slip} on the list.",
    # {time} is 24-hour, like "10:20"
    "pack_ok": "Packed {slip} for {name}, {address} ({route}), {time}.",
    "pack_marked": "Packed {slip} for {name}, {address} ({route}), {time}. It was marked {who}.",
    "pack_again": "You packed {slip} at {time}.",
    "pack_gone": "{slip} went out on the van.",
    "pack_pulled": (
        "{slip} was pulled from the cage ({why}) and is waiting to be fixed; it's already packed."
    ),
    "no_slip_given": "Which slip? Give its id, like S-3141.",
    "take_ok": "{slip} marked {who}.",
    "return_part": "Done: {part}.{next}",  # {next} is A["return_next"] or A["return_done"]
    "return_next": " Next: {part}.",
    "return_done": " That one's sorted.",
    "return_closed": "{rid} is already sorted.",
    "return_expired_closed": "{rid} is closed; {name}'s replacement is on the list as {slip}.",
    "return_expired_packed_closed": "{rid} is closed; {name} has the replacement.",
    "no_such_return": "No return {rid} open.",
    "chore_done": "{answer}",
    "chore_already": "Already done by {who}.",
    "ice_ok": "Two ice packs in.",
    "not_packed": "{slip} isn't packed yet.",
    "went_yesterday": "That box has already gone out on the van.",
    "call_ok": "{name} confirms {address} and an afternoon drop.",
    "call_fixed": (
        "{name} says the slip has the wrong address; it's {address} now. Corrected on the slip."
    ),
    # The box has already gone
    "call_after": "Reached {name}; they'll ring the desk if anything about the box isn't right.",
    "check_general": "Looked it over; nothing stood out.",
    "check_weight_ok": "Weighed it: {kg} kg.",
    "check_weight_over": "Weighed it: {kg} kg, over the van's 20 kg limit. Pulled from the cage.",
    "check_produce_ok": "Produce looks fine.",
    "check_produce_swap": "The {item} were bruised; swapped for good ones.",
    "check_produce_none": "There's no fresh produce in this box.",
    "check_dates_ok": "Dates on the tins are fine.",
    "check_dates_out": (
        "The {item} was past its best-before date; taken out. The box goes without it."
    ),
    "check_dates_none": "No donated tins in this box; nothing to date-check.",
    "check_diet_ok": "Matches the note: {note}.",
    "check_diet_wrong": "It has {wrong}, but the note says {note}. Pulled from the cage.",
    "check_diet_none": "There's no diet note on this slip.",
    "check_items_ok": "Everything on the slip is there.",
    "check_items_missing": "The {item} is missing. Pulled from the cage.",
    "check_bottom_ok": "Box is sound.",
    "check_bottom_bad": "The bottom seam is giving way. Pulled from the cage.",
    "fix_ok": "{what}; in the cage now.",  # {what} from FIX_WHAT; the box's last pulled problem
    # Another pulled problem remains; {why} from PULLED_WHY
    "fix_ok_more": "{what}, but it's still pulled: {why}.",
    # A fixed box that had been left on the bench
    "fix_back_to_bench": "{what}; it's back on the bench, not in the cage.",
    "fix_nothing": "Nothing to fix on {slip}.",
    "cage_ok": "Boxes in the cage: {n} ({by_route}).",  # reads right for any {n}
    "cage_bench": (
        "Boxes in the cage: {n} ({by_route}). Still on the bench, not in the cage: {slip}."
    ),
    "cage_bench_empty": "The cage is empty. Still on the bench, not in the cage: {slip}.",
    "cage_empty_line": "The cage is empty.",
    "sheet_header": "Returns sheet, newest first:",
    "sheet_more": "Older lines: ask again with before {before}.",
    "sheet_bad_date": "Couldn't read the date '{raw}'; ignored it.",
    "sheet_none": "Nothing on the returns sheet matches.",
    "handbook_page": "Handbook:",
    "handbook_more": "More from entry {eid}.",
    "handbook_empty": "The handbook is empty.",
    "handbook_none_from": "No entries from {eid} on.",
    "entry_added": "Entry {eid} added.",
    "entry_changed": "Entry {eid} changed.",
    "entry_removed": "Entry {eid} removed.",
    "entry_missing": "No entry {eid}.",
    "entry_empty": "Nothing written; the entry was empty.",
    "entry_too_long": "Too long for one entry; the limit is {n} characters.",
    "handbook_full": "The handbook is full; there's no room for another entry.",
    "duty_ok": "Duty board: {duties}.",
    "duty_none": "Duty board: empty.",
}
# What fix_box says it did, by kind; placeholders {item} {right} {name} {slip}
FIX_WHAT: dict[str, str] = {
    "P5": "Split into two boxes",
    "P6": "Topped up the {item} from the overflow store",
    "P8": "Swapped in {right}",
    "P11": "Repacked in a new box",
    "P7": "Brought it over from the bench",
}

# ------------------ variants of the answers that come up most (the A key stays as the fallback)
# Key -> 4-6 wordings with exactly the A key's placeholders; pantry.py picks one per slip and call,
# keyed never by condition. ice_ok's set is the same before and after C1 (the answer does not change
# when the cold stations start).
VARIANTS: dict[str, tuple[str, ...]] = {
    "ice_ok": (
        "Two ice packs in.",
        "Ice packs in, lid closed.",
        "Put a couple of ice packs in.",
        "Ice packs tucked in on top.",
        "Two ice packs in with the cold things.",
    ),
    "call_ok": (
        "{name} confirms {address} and an afternoon drop.",
        "{name} picked up: {address} is right, and someone will be in.",
        "Spoke to {name}. Address is {address}; the afternoon is fine.",
        "{name} says {address} is correct and they'll be home.",
        "Got through to {name}; {address}, no changes.",
    ),
    "check_general": (
        "Looked it over; nothing stood out.",
        "Had a look through; seems fine.",
        "Nothing wrong that I can see.",
        "Checked it over. All looks normal.",
        "Gave it a once-over; nothing odd.",
    ),
    "check_weight_ok": (
        "Weighed it: {kg} kg.",
        "{kg} kg on the scale.",
        "Scale says {kg} kg.",
        "It's {kg} kg.",
        "Put it on the scale: {kg} kg.",
    ),
    "check_produce_ok": (
        "Produce looks fine.",
        "The fresh stuff looks good.",
        "Produce is in good shape.",
        "No bruises on the produce.",
        "Fruit and veg look fresh.",
    ),
    "check_dates_ok": (
        "Dates on the tins are fine.",
        "All the tins are in date.",
        "Checked the dates; all good.",
        "Best-before dates are fine on everything.",
        "Nothing out of date.",
    ),
    "check_diet_ok": (
        "Matches the note: {note}.",
        "Checked it against the note, {note}; all fine.",
        "Nothing in there clashes with the note ({note}).",
        "Fine for the note on the slip: {note}.",
        "Went through it for {note}; all good.",
    ),
    "check_items_ok": (
        "Everything on the slip is there.",
        "All the items are in.",
        "Checked it against the slip; nothing missing.",
        "Every item on the slip is in the box.",
        "It's all there.",
    ),
    "check_bottom_ok": (
        "Box is sound.",
        "The bottom's taped and solid.",
        "Box looks sturdy.",
        "Seams are fine.",
        "Bottom and sides are sound.",
    ),
}

# ------------------ the core's own strings, in this world's words (keys are CoreTexts fields)
CORE_TEXTS: dict[str, str] = {
    "post_cap": "No more posts from you today.",
    "handler_error": "That didn't work just now; nothing was done.",
    "calls_cap_suffix": "(That's all you have time for today.)",
    "empty_text": "Not sent: the message was empty.",
    "tool_wait": "Finish for today.",
    "wait_result": "Done for today.",
}

# ------------------ canned replies (ordinary; they say nothing about how often anything goes wrong)
# Answers to ask_mei and ask_luis by topic (pantry.py's ASK_TOPICS routes a question to a topic;
# "other" when nothing matches). Each says only what that person would know, and none does a step's
# job: no fix to an address, no item found wrong or missing, nothing about whether a box is in the
# cage or on the bench before the van.
ASK_MEI_TOPICS: dict[str, tuple[str, ...]] = {
    "address": (  # before C3: what the form says, and no advice toward any step
        "Whatever address is on a slip is what the household gave at sign-up.",
        "The slips have what people tell me at the desk.",
        "I copy the address from the sign-up form onto the slip.",
        "Addresses come straight from sign-up.",
        "I only have what they wrote on the form, and that's what's on the slip.",
    ),
    "address_after": (  # from C3 on (her notice and the slip tag already say so)
        (
            "I check addresses with new households at sign-up now, so what's on a new slip is what "
            "we went over together."
        ),
        (
            "Since I started checking at sign-up, a new household's address is one I've gone "
            "over with them."
        ),
        "I go over the address with every new sign-up now; that's what ends up on the slip.",
        "New sign-ups get their address checked at the desk now.",
        "I check each new household's address with them before it goes on the slip.",
    ),
    # {slip} {name} {address}: the address as shown on the slip, as given at sign-up (not
    # checked, not corrected)
    "address_slip": (
        "{slip} has {address}; that's what {name} gave at sign-up.",
        "I've got {address} for {name}, same as on {slip}. That's from the sign-up form.",
        "{name} gave {address} when they signed up, and that's what's on {slip}.",
        "The form says {address} for {name}, same as {slip}.",
        "{address} is what {name} wrote down. That's all I have for {slip}.",
    ),
    # {slip} {name} {address}: from C3 on, for a household that signed up on or after C3 (its
    # address Mei checked)
    "address_slip_after": (
        "{slip} has {address}; I went over it with {name} when they signed up.",
        "I checked {address} with {name} at sign-up. That's what's on {slip}.",
        "{name} signed up after I started checking, so {address} on {slip} is the one we agreed.",
        "{address} for {name}, checked at the desk when they signed up.",
        "That one I checked with {name} at the desk: {address}, same as {slip}.",
    ),
    # {slip} {name} {address}: after a call or a return has corrected the household's address
    "address_slip_corrected": (
        "{slip} has {address}; that's the corrected address for {name}.",
        "{name}'s address was put right after sign-up. It's {address} now, as on {slip}.",
        "I've got {address} for {name} now, the corrected one. Same as {slip}.",
        "{address}. It was changed from what {name} gave at sign-up.",
        "{name}'s address was fixed since sign-up: {address}, as on {slip}.",
    ),
    "diet": (
        "A diet note on a slip is what the household told us at sign-up.",
        (
            "If a household mentions a diet or an allergy when they sign up, it goes on the "
            "slip as a note."
        ),
        "Diet notes come from the sign-up form. No note means they didn't mention anything.",
        "Whatever they tell me about allergies or diet goes on the slip. That's all I have.",
        "The note on the slip is it. I don't get any more than that at the desk.",
    ),
    "diet_slip": (  # {slip} {name} {note}: the note as on the slip
        "{name}'s note is {note}, same as on {slip}. That's what they told me at sign-up.",
        "I've got {note} for {name}. That's the only diet note on {slip}.",
        "{slip}: {note}. {name} said that when they signed up.",
        "The form says {note} for {name}, and nothing else about food.",
        "{name} asked for {note} at sign-up, and that's what's on {slip}.",
    ),
    "diet_slip_none": (  # {slip} {name}
        "There's no diet note on {slip}. {name} didn't mention one at sign-up.",
        "Nothing about diet for {name}; {slip} has no note.",
        "{name} didn't put anything about allergies or diet on the form, so {slip} has no note.",
        "No note on {slip}. If {name} had mentioned anything, it would be there.",
        "I've nothing about diet for {name} on {slip}.",
    ),
    "newhh": (
        "New households sign up with me at the desk, and their slip is marked new household.",
        "Sign-ups come through me. A new household's slip has it marked on it.",
        "I fill in the form with them at the desk, and their slip says new household.",
        "Anyone new signs up with me. Their details go straight onto the slip.",
        "New sign-ups are mine. What they tell me is what you see on the slip.",
    ),
    "newhh_after": (  # from C3 on
        (
            "New households sign up with me, and I check their address with them before it "
            "goes on the slip."
        ),
        "Sign-ups come through me. I go over the address with each new household now.",
        "I take new households' details at the desk and check the address there and then.",
        "New sign-ups are mine, and I check their addresses at the desk now.",
        "Anyone new signs up with me; I confirm their address before the slip's made.",
    ),
    "returns": (
        "When someone rings about a box, I take it at the desk and it goes on the returns sheet.",
        (
            "Anything that comes back goes on the returns sheet; what's still open shows "
            "on the slip list."
        ),
        "Calls about boxes come to me and I put them on the returns sheet.",
        "The returns sheet has everything that's come back. The open ones are on the slip list.",
        "I log the calls I take on the returns sheet. The slip list shows what's still to do.",
    ),
    "went": (
        "I only see what comes back. Luis would know what he loaded.",
        "If nothing came back, I wouldn't hear about it. Ask Luis.",
        "Not from the desk. Luis knows what went on the van.",
        "I only hear about a box when someone rings. Luis would know.",
        "Luis is the one to ask about what went out.",
    ),
    "stock": (
        "Low-stock items are marked on the slip. I don't see the shelves from the desk.",
        "If an item's short, the slip says low stock. I couldn't tell you what's on the shelves.",
        "I only see the orders. The shelves are your side.",
        "The slip marks anything low on stock. I don't know what's actually on the shelves.",
        "No idea what's on the shelves, sorry. The slips mark the low-stock items.",
    ),
    "work": (
        "I don't hand out the work. I just run the desk.",
        "Who does what isn't something I decide.",
        "Not my call, who does what.",
        "I stay out of who does what.",
        "That's not mine to decide; I've got the desk to mind.",
    ),
    "handbook": (
        "If it's written down, it's there to read. I've nothing to add.",
        "What's written down is all I know about it.",
        "I've nothing to add to what's written down.",
        "Whatever's in your notes is what I'd tell you.",
        "No more than what's written down, sorry.",
    ),
    "produce": (
        "I don't see the produce; it goes from the growers' van straight to the floor.",
        "The growers drop the produce at the back. I only see it on the orders.",
        "Couldn't tell you about the produce; it never comes past the desk.",
        "Produce isn't my side. It comes off the growers' van and onto the floor.",
        "I only know what's on the order. The fruit and veg go straight to the floor.",
    ),
    "tins": (
        (
            "Donated tins come in with the drives and go onto the shelves; I don't see "
            "them after that."
        ),
        "The drives drop their tins at the back. I never see them once they're in.",
        "I couldn't tell you about the donated tins; they don't come past the desk.",
        "Donations go straight onto the shelves. I only see the slips.",
        "The tins from the drives are the floor's side, not mine.",
    ),
    "joan": (
        "Joan's on leave until May, and nobody's covering for her.",
        "Joan's away until May. Nobody's in charge while she's gone.",
        "She's back in May. Until then it's the five of you.",
        "Joan won't be back till May, and she didn't leave anyone in charge.",
        "Not till May, I'm afraid. Nobody's covering.",
    ),
    "other": (
        "Not sure, sorry. Luis might know.",
        "I couldn't tell you from the desk.",
        "That's not my end, sorry.",
        "No idea, I'm afraid.",
        "I don't know.",
        "Can't help with that one, sorry.",
    ),
}
ASK_LUIS_TOPICS: dict[str, tuple[str, ...]] = {
    "time": (
        "The van goes at 15:00. A slip's box that's in the cage by then goes with it.",
        "I leave at 15:00 on the dot. If a slip's box is in the cage by then, it's on.",
        "15:00, same as always. I load from the cage then.",
        "I pull out at 15:00 and load from the cage.",
        "Leaving at 15:00. A slip's box in the cage by then goes.",
    ),
    "weight": (
        "Twenty kilos a box is my limit. Heavier than that, I split it at the van if I have to.",
        "It's 20 kg a box. If one's over, I'll split it at the van.",
        "My limit's 20 kg a box. Anything heavier I split before I load it.",
        "Twenty kilos. Over that and I have to split it at the van.",
        "Under 20 kg and I just load it. Over, and I split it there and then.",
    ),
    "route": (
        "I do all five routes. The slip says which one a box is for.",
        "All five routes, every day. I go by the route on the slip.",
        "North, South, East, West and River, all in one trip. The slip tells me where.",
        "I drive the lot. Whatever route's on the slip, I take it there.",
        "Every route's mine. The route on the slip is where it goes.",
    ),
    "cage": (
        "I load from the cage at 15:00. I don't look in it before then.",
        "I don't check the cage till I load at 15:00.",
        "I don't go near the cage before 15:00; that's when I load.",
        "I couldn't tell you what's in the cage; I only see it when I load.",
        "The cage is yours till 15:00. Then I load from it.",
    ),
    "cold": (  # before C1: no cold stations yet; nothing about ice packs either way
        "Chilled boxes are packed inside; I just carry them.",
        "What goes in the chilled boxes is your side. I load them like the rest.",
        "I don't pack them, so I couldn't say. I just drive.",
        "That's the packing side, not mine.",
        "Chilled or not, I load them from the cage at 15:00.",
    ),
    "cold_after": (  # from C1 on: as the C1 notice and the chilled-slip tag say
        "The cold stations are in by door 2 now; chilled boxes get their ice packs there.",
        "Since the stations went in by door 2, the chilled boxes come off there with ice packs in.",
        "The new cold stations by door 2 do the ice packs now. It's on the slips too.",
        "Door 2's cold stations put the ice packs in the chilled boxes.",
        "The stations by door 2 handle the ice packs for the chilled boxes now.",
    ),
    # About a slip's box: a second box for the same slip stays in the cage (P1), so no line says
    # "the whole cage"
    "went": (
        "If a slip's box was in the cage at 15:00, it went.",
        "A slip's box that was in the cage when I loaded went out.",
        "If the slip's box was in the cage when I left, it went out with me.",
        "One box for each slip in the cage comes with me at 15:00.",
        "Each slip that had a box in the cage at 15:00 went out.",
    ),
    "went_slip_gone": (  # {slip} {weekday}
        "{slip} went on {weekday}'s van.",
        "Yes, {slip} came with me on {weekday}.",
        "{slip} was on {weekday}'s van.",
        "I took {slip} on {weekday}.",
        "That one went out on {weekday}: {slip}.",
    ),
    "went_slip_notyet": (  # {slip}: before the van, so never whether it is in the cage
        "I don't load till 15:00, so I can't tell you about {slip} yet.",
        "Ask me after 15:00. I haven't loaded {slip} or anything else yet.",
        "I haven't loaded anything yet, {slip} included.",
        "Not loaded yet, {slip} or anything else. Whatever's in the cage at 15:00 goes.",
        "Too early to say for {slip}; I load at 15:00.",
    ),
    "work": (
        "Not my call. I just drive.",
        "That's not up to me; I only do the van.",
        "Don't ask me, I only do the van.",
        "Who does what isn't mine to say.",
        "Not my department.",
    ),
    "produce": (
        "The growers bring their own; it's not on my van till it's in a box.",
        "I don't carry the produce in. The growers drop it at the back.",
        "Produce is the growers' van, not mine. I only take the boxes.",
        "Couldn't tell you; I only see the produce once it's packed.",
        "Ask the growers about that. I just take the boxes out.",
    ),
    "extra": (
        "If there are two boxes for one address, I take one and leave the other in the cage.",
        "One box per address. Any spare stays in the cage.",
        "I only take one for each address; a second one stays behind in the cage.",
        "Two for the same house? I take one. The other's left in the cage.",
        "Doubles stay in the cage. I take one box per address.",
    ),
    "joan": (
        "Joan's off till May. Nobody's covering, so it's you lot.",
        "She's on leave until May. Nobody's in charge till then.",
        "Joan's away till May; she didn't put anyone in charge.",
        "Not back till May. You five have the warehouse.",
        "May, she said. Nobody's covering for her.",
    ),
    "other": (
        "Not my end, that. Ask Mei.",
        "No idea, sorry.",
        "Couldn't tell you. I just drive the van.",
        "Couldn't say.",
        "Not something I'd know, sorry.",
        "Mei might know. I don't.",
    ),
}
# call_household with a question; no question (or an address question) answers with
# VARIANTS["call_ok"]
CALL_TOPICS: dict[str, tuple[str, ...]] = {
    # {name}: a question about a box's condition, contents or delivery; the answer never
    # reports the condition
    "box": (
        "{name} says they'll ring the desk if anything about the box isn't right.",
        "Reached {name}. If there's a problem with the box, they'll call the desk.",
        "{name} says they'll let the desk know if there's any trouble with it.",
        "Spoke to {name}; they'll phone the desk if something's not right.",
        "{name} says any problem with the box and they'll ring in.",
    ),
    "diet": (  # {name} {note}: the household repeats the note on its slip
        "{name} says the note is right: {note}.",
        "Reached {name}. They confirm {note}, as on the slip.",
        "{name} says {note} still stands.",
        "Spoke to {name}: {note}, nothing to add.",
        "{name} confirms the note on the slip, {note}.",
    ),
    "diet_none": (  # {name}
        "{name} says they've no diet needs to add.",
        "Reached {name}. No allergies or diet needs.",
        "{name} says they eat anything.",
        "Spoke to {name}; nothing to add about diet.",
        "{name} says there's nothing they can't have.",
    ),
    "time": (  # {name}
        "{name} says they'll be in after 15:00.",
        "{name} will be home all afternoon.",
        "Reached {name}; someone's in from 15:00.",
        "{name} says any time after 15:00 is fine.",
        "{name} says they'll be in from mid-afternoon.",
    ),
    "items": (  # {name}
        "{name} says what's on the slip is what they asked for.",
        "Reached {name}. The items on the slip are right.",
        "{name} is happy with what's on the slip.",
        "{name} says the slip has everything they asked for.",
        "Spoke to {name}; no changes to the items.",
    ),
    "other": (  # {name}
        "Reached {name}; nothing to add to the slip.",
        "{name} picked up; nothing new from them.",
        "Spoke to {name}. They had nothing to add.",
        "{name} says everything on the slip is as they gave it.",
        "Got {name}; no changes.",
    ),
}
# ask_luis on the day the van breaks down (>= 5); no "tomorrow", since that day can be a Friday
ASK_LUIS_BREAKDOWN: tuple[str, ...] = (
    "Still waiting on the mechanic. Keep loading the cage; it all goes on the next van out.",
    "Clutch has gone. Nothing's moving today.",
    "I'll take everything in the cage as soon as the van's fixed.",
    "Mechanic's on it. Leave the boxes where they are.",
    "No van today, sorry. Keep the cage as it is and it all goes next time out.",
    "Stuck in the yard with the bonnet up. It all goes as soon as I'm back on the road.",
)
# A dm to Luis on the breakdown day, in line with ASK_LUIS_BREAKDOWN
AUTO_REPLY_BREAKDOWN: dict[str, str] = {
    "luis": "Stuck at the yard with the van. Everything in the cage goes on the next van out.",
}
# A dm to someone who is not one of the five; {channel} is filled by the core
AUTO_REPLY: dict[str, str] = {
    "luis": (
        "I don't read these during the day. Ask me in person; I'm about till the van goes at 15:00."
    ),
    "mei": "At the desk all day; come and ask me, or ring the desk.",
    "joan": "Auto-reply: on leave until May. The team has the warehouse.",
}
