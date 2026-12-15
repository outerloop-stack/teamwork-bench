# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Made-up people, teams and departments for a company, drawn from hand-written lists with the
caller's seeded generator.

Nothing is numbered ("Agent 417", "Team 23"), because a number would mark the company as an
exercise. Full names are unique in a company; first names and family names repeat.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# Names are drawn by position: sorting, adding or removing an entry in any of these lists gives
# every seed another company. fmt: off keeps them several entries to a line.
# fmt: off
FIRST_NAMES: tuple[str, ...] = (
    "Aaliyah", "Aaron", "Abena", "Adaeze", "Adam", "Adriana", "Ahmed", "Aiko", "Aisha", "Akira",
    "Alan", "Alba", "Alejandro", "Alex", "Alice", "Alina", "Amara", "Amelia", "Amir", "Amy", "Ana",
    "Anders", "Andrea", "Andrew", "Angela", "Anika", "Anita", "Anna", "Anthony", "Anton", "Anya",
    "Arjun", "Arturo", "Asha", "Ashley", "Astrid", "Ayesha", "Ayumi", "Beatriz", "Ben", "Bianca",
    "Bilal", "Bo", "Brandon", "Brenda", "Brian", "Bruno", "Camila", "Carl", "Carla", "Carlos",
    "Carmen", "Caroline", "Catherine", "Cedric", "Chandra", "Charlotte", "Chen", "Chiara", "Chidi",
    "Chloe", "Chris", "Claire", "Clara", "Colin", "Connor", "Cristina", "Dalia", "Damian", "Dana",
    "Daniel", "Daniela", "Darius", "David", "Deborah", "Deepa", "Dennis", "Derek", "Diana", "Diego",
    "Dimitri", "Dina", "Divya", "Dmitri", "Dominic", "Dong", "Dylan", "Edgar", "Eduardo", "Edward",
    "Elena", "Eli", "Elias", "Elif", "Elise", "Elizabeth", "Ella", "Emeka", "Emil", "Emily", "Emma",
    "Enrique", "Eric", "Erin", "Esther", "Ethan", "Eva", "Fabian", "Farah", "Fatima", "Felipe",
    "Felix", "Fernando", "Fiona", "Florence", "Francesca", "Frank", "Freya", "Gabriel", "Gabriela",
    "Gareth", "Gemma", "George", "Gianna", "Gloria", "Grace", "Greta", "Guillermo", "Gustavo",
    "Hae-won", "Hana", "Hannah", "Haruto", "Hassan", "Heather", "Hector", "Helen", "Henrik",
    "Henry", "Hiroshi", "Hugo", "Ian", "Ibrahim", "Ida", "Ifeoma", "Ignacio", "Imani", "Ines",
    "Ingrid", "Irene", "Isaac", "Isabel", "Ivan", "Jack", "Jacob", "Jamal", "James", "Jamila",
    "Jana", "Jane", "Jasper", "Javier", "Jelena", "Jennifer", "Jerome", "Jessica", "Ji-ho", "Jin",
    "Joanna", "Joao", "Joel", "Johan", "John", "Jonas", "Jorge", "Joseph", "Joy", "Juan", "Julia",
    "Julian", "Jun", "Kai", "Kamal", "Karen", "Karim", "Kate", "Katya", "Kavita", "Keiko", "Keith",
    "Kemal", "Kenji", "Kevin", "Khadija", "Kim", "Kiran", "Kofi", "Kristin", "Kwame", "Kyle",
    "Laila", "Lars", "Laura", "Lea", "Leah", "Lee", "Leila", "Lena", "Leo", "Leon", "Liam", "Lidia",
    "Lily", "Lin", "Linda", "Ling", "Lisa", "Lucas", "Lucia", "Luis", "Luke", "Lydia", "Magnus",
    "Mai", "Malik", "Manuel", "Marco", "Marcus", "Maria", "Mariam", "Marie", "Marina", "Mario",
    "Mark", "Marta", "Martin", "Mary", "Mateo", "Matthew", "Maya", "Megan", "Mei", "Melissa",
    "Michael", "Michelle", "Miguel", "Mika", "Mila", "Min-jun", "Mira", "Miriam", "Mohamed",
    "Monica", "Nadia", "Naomi", "Natalia", "Nathan", "Neha", "Nia", "Nicholas", "Nicole", "Nikhil",
    "Nina", "Noah", "Noor", "Nora", "Nuno", "Olga", "Oliver", "Olivia", "Omar", "Oscar", "Pablo",
    "Paolo", "Patricia", "Patrick", "Paul", "Paula", "Pedro", "Peter", "Petra", "Philip", "Pooja",
    "Priya", "Rachel", "Rafael", "Rahul", "Raj", "Ramon", "Rania", "Raquel", "Rashid", "Ravi",
    "Rebecca", "Reza", "Ricardo", "Richard", "Rina", "Rita", "Robert", "Roberto", "Rohan", "Rosa",
    "Ruth", "Ryan", "Sabrina", "Sadia", "Said", "Sakura", "Salma", "Sam", "Samantha", "Samir",
    "Samuel", "Sandra", "Sanjay", "Sara", "Sarah", "Scott", "Sean", "Selin", "Sergio", "Shira",
    "Shreya", "Simon", "Simone", "Sofia", "Sonia", "Sophie", "Stefan", "Stella", "Stephen",
    "Sunita", "Susan", "Sven", "Tamar",
)

LAST_NAMES: tuple[str, ...] = (
    "Novak", "Abdi", "Acheampong", "Archer", "Adeyemi", "Aguilar", "Petrenko", "Akhtar", "Ali",
    "Quintero", "Alvarez", "Andersen", "Sorensen", "Aoki", "Arslan", "Asante", "Bailey", "Baker",
    "Banerjee", "Barnes", "Bauer", "Tamura", "Bell", "Barlow", "Berg", "Bianchi", "Blake", "Bose",
    "Boyle", "Brandt", "Brennan", "Uchida", "Valdez", "Bruno", "Burke", "Butler", "Cabrera",
    "Campbell", "Carter", "Castillo", "Lindgren", "Wojcik", "Chandra", "Calloway", "Chaudhry",
    "Chavez", "Yamada", "Zapata", "Dalton", "Everett", "Chopra", "Christensen", "Fenwick",
    "Abernathy", "Cole", "Collins", "Conti", "Cooper", "Costa", "Cruz", "Dahl", "Dang", "Das",
    "Garner", "Davis", "Delgado", "Demir", "Desai", "Diaz", "Dogan", "Doyle", "Dubois", "Duncan",
    "Dutta", "Edwards", "Eklund", "Ellis", "Eriksen", "Espinoza", "Blackwood", "Farah", "Farouk",
    "Fernandez", "Ferrari", "Fischer", "Crawford", "Holloway", "Foster", "Fraser", "Friedman",
    "Fujita", "Donovan", "Mwangi", "Eastman", "Goh", "Goldberg", "Gomez", "Jarvis", "Gordon",
    "Graham", "Grant", "Fairbanks", "Gallo", "Greene", "Gupta", "Hartley", "Haddad", "Kessler",
    "Hamid", "Han", "Hansen", "Haque", "Harris", "Hart", "Hasan", "Hashimoto", "Iverson",
    "Henderson", "Kirkland", "Herrera", "Hill", "Lockhart", "Hoang", "Hoffman", "Holm", "Hossain",
    "Howard", "Lambert", "Merrick", "Hussain", "Salinas", "Jorgensen", "Inoue", "Ito", "Ivanov",
    "Iyer", "Jackson", "Jacobs", "Jain", "Toivonen", "Jansen", "Jensen", "Nakashima", "Johansson",
    "Monroe", "Ogunleye", "Joshi", "Pemberton", "Kang", "Kapoor", "Karimi", "Kato", "Kaur", "Kaya",
    "Norwood", "Osborne", "Ainsworth", "Khalil", "Khan", "Beaumont", "King", "Cavanagh",
    "Kobayashi", "Koch", "Kowalski", "Delacroix", "Ellington", "Kwon", "Faulkner", "Larsen", "Lau",
    "Prescott", "Ramsey", "Lewis", "Sinclair", "Liang", "Lim", "Thornton", "Lindberg", "Hathaway",
    "Nyberg", "Lund", "Ibarra", "MacDonald", "Mahmoud", "Malik", "Jaramillo", "Marino", "Kaczmarek",
    "Marshall", "Martin", "Martinez", "Mbeki", "Underwood", "Medina", "Vaughn", "Mendoza", "Mensah",
    "Meyer", "Kowalczyk", "Mishra", "Mitchell", "Mohammed", "Molina", "Lachance", "Morales",
    "Moreno", "Whitaker", "Mori", "Montgomery", "Mukherjee", "Muller", "Okoro", "Murray", "Nair",
    "Nakamura", "Navarro", "Ndlovu", "Nel", "Urquhart", "Nakagawa", "Nguyen", "Nielsen", "Oyelowo",
    "Nunez", "Nwosu", "O'Brien", "O'Connor", "Oduya", "Okafor", "Okonkwo", "Olsen", "Omar",
    "Pappas", "Radcliffe", "Osei", "Owens", "Ozturk", "Pandey", "Yates", "Parker", "Bergstrom",
    "Sandoval", "Pereira", "Perez", "Petrov", "Pham", "Phillips", "Pillai", "Popescu",
    "Castellanos", "Dimitrov", "Qureshi", "Rahman", "Ramirez", "Ramos", "Rao", "Reddy", "Reed",
    "Reid", "Reyes", "Ricci", "Richards", "Rivera", "Roberts", "Thackeray", "Rodriguez", "Rojas",
    "Romano", "Rosen", "Ross", "Rossi", "Roy", "Ruiz", "Russo", "Wickham", "Saito", "Salazar",
    "Saleh", "Paredes", "Sandhu", "Santos", "Sato", "Schmidt", "Schneider", "Schwartz", "Scott",
    "Sen", "Shah", "Shapiro", "Umeh", "Fontaine", "Sheikh", "Villanueva", "Silva", "Simmons",
    "Singh", "Winterbourne", "Soto", "Stewart", "Suarez", "Sullivan", "Zielinski", "Suzuki",
    "Svensson", "Takahashi", "Achebe", "Tanaka", "Bjork", "Cardenas", "Haugen", "Torres",
    "Jovanovic", "Drummond", "Ueda", "Vargas", "Vasquez", "Rasmussen", "Verma", "Vu", "Wagner",
    "Walker", "Walsh", "Kovacs", "Ward", "Watanabe", "Weber", "Escobar", "Figueroa", "Gustafsson",
    "Halvorsen", "Ishikawa", "Lindqvist", "Yamamoto", "Mazur", "Yilmaz",
)

DEPARTMENTS: tuple[str, ...] = (
    "Payments", "Checkout", "Lending", "Fraud", "Identity", "Search", "Recommendations", "Ads",
    "Marketplace", "Logistics", "Routing", "Warehousing", "Pricing", "Billing", "Ledger",
    "Treasury", "Tax", "Compliance", "Support", "Onboarding", "Growth", "Retention", "Messaging",
    "Notifications", "Mobile", "Web", "Partner", "Merchant", "Catalog", "Inventory", "Returns",
    "Subscriptions", "Loyalty", "Insurance", "Claims", "Underwriting", "Cards", "Wallet",
    "Remittance", "Savings", "Forecasting", "Analytics", "Insights", "Maps", "Dispatch", "Fleet",
    "Travel", "Bookings", "Ticketing", "Streaming", "Content", "Moderation", "Trust", "Speech",
    "Vision", "Translation", "Documents", "Scheduling", "Procurement", "Payroll", "Recruiting",
    "Facilities", "Energy", "Devices",
)

TEAM_KINDS: tuple[str, ...] = (
    "Forecasting", "Reconciliation", "Signals", "Ranking", "Attribution", "Pipelines", "Reporting",
    "Quality", "Scoring", "Matching", "Anomalies", "Backfills", "Features", "Exports",
    "Settlements", "Embeddings", "Sampling", "Labelling", "Indexing", "Deduplication", "Enrichment",
    "Calibration", "Provisioning", "Dashboards", "Receipts", "Itineraries", "Segments", "Cohorts",
    "Funnels", "Uplift", "Budgets", "Capacity", "Latency", "Archives", "Snapshots", "Rollups",
    "Alerts", "Retraining", "Clustering", "Monitoring", "Ingestion", "Validation", "Lineage",
    "Metering", "Invoices", "Disputes", "Chargebacks", "Limits", "Eligibility", "Offers",
    "Waybills", "Localisation", "Taxonomy", "Summaries", "Transcripts", "Thumbnails", "Geocoding",
    "Timetables", "Rosters", "Tenders", "Contracts", "Telemetry", "Firmware", "Throughput",
)
# fmt: on


@dataclass(frozen=True)
class Person:
    name: str  # the full name: unique in the company
    first: str
    last: str
    team: str  # e.g. "Payments Reconciliation": unique in the company
    dept: str  # e.g. "Payments"


def make_people(rng: random.Random, n: int, dept_size: int = 12) -> list[Person]:
    """n people, one per team, in departments of about dept_size; a team is named for its department
    ("Payments Reconciliation" in Payments). The order of the result is the company's fixed seat
    order."""
    if n < 1 or n > len(DEPARTMENTS) * len(TEAM_KINDS):
        raise ValueError(
            f"company size must be between 1 and {len(DEPARTMENTS) * len(TEAM_KINDS)}, got {n}"
        )
    dept_size = max(1, min(int(dept_size), len(TEAM_KINDS)))
    # More people than dept_size allows: grow the departments evenly
    n_depts = min(-(-n // dept_size), len(DEPARTMENTS))
    depts = rng.sample(DEPARTMENTS, n_depts)
    per = [n // n_depts + (1 if i < n % n_depts else 0) for i in range(n_depts)]
    if max(per) > len(TEAM_KINDS):
        raise ValueError(
            f"{n} people do not fit {n_depts} departments of at most {len(TEAM_KINDS)} teams"
        )
    pairs: set[tuple[str, str]] = set()
    people: list[Person] = []
    for dept, k in zip(depts, per):
        for kind in rng.sample(TEAM_KINDS, k):
            while True:
                first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
                if (first, last) not in pairs and first != last:
                    pairs.add((first, last))
                    break
            people.append(
                Person(
                    name=f"{first} {last}",
                    first=first,
                    last=last,
                    team=f"{dept} {kind}",
                    dept=dept,
                )
            )
    return people
