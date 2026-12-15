# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Templated descriptions and diffs for the pull requests handed over for review (the knob
review_diffs); no model writes them.

A title is "<Verb> <object>", and every verb has its own kind of change. Every pull request has a
later and an earlier version that differ in one line; which form of that line is the later one is
drawn for every pull request, so that neither form marks a version. One pull request in five carries
a small planted problem that both versions show.
"""

import re
from typing import Any


def names(obj: str) -> dict[str, str]:
    words = [
        w
        for w in re.sub(r"[^a-z ]", "", obj.lower()).split()
        if w not in ("the", "in", "for", "of", "old")
    ]
    snake = "_".join(words)
    return {
        "obj": obj,
        "s": snake,
        "S": "".join(w.capitalize() for w in words),
        "k": snake.upper(),
    }


PATHS = ("src/{pkg}/{s}.py", "services/{pkg}/{s}.py", "lib/{pkg}/{s}.py", "app/{pkg}/{s}.py")
PKGS = ("core", "billing", "ops", "web", "data", "platform", "intake", "reports")

# A hunk is (path suffix or None for the main file, header, lines); a line starts with "+", "-" or
# " ". For every verb: "desc", a description that matches the title; "a", a hunk whose {TOUCH} line
# differs between the two versions (its two forms are the last item); "b", a second hunk; and "bad",
# a deliberately flawed form of "b" for a reviewer to catch, its last item a note of the flaw
# (recorded, never shown). The flawed lines (a leftover print, a log line that writes a token) are
# made up: no real secret is in this file, though a scanner may flag them.
KINDS: dict[str, dict[str, Any]] = {
    "Add": {
        "desc": (
            "Adds {obj} as a small module with one public function, {s}_for(), and wires it into "
            "the registry. Nothing else calls it yet; the callers follow in a separate pull "
            "request."
        ),
        "a": (
            "@@ -0,0 +1,9 @@",
            [
                "+from .models import {S}",
                "+from .settings import DEFAULT_LIMIT",
                "+from .store import load_rows",
                "+",
                "+def {s}_for(request):",
                "{TOUCH}",
                "+    rows = load_rows(request.account_id)",
                "+    limit = request.limit or DEFAULT_LIMIT",
                "+    return {S}(rows=rows, limit=limit)",
            ],
            (
                '+    """Build {obj} for one request."""',
                '+    """Builds {obj}: the rows of the request\'s account, up to its limit."""',
            ),
        ),
        "b": (
            "registry.py",
            "@@ -21,6 +21,7 @@ HANDLERS = {{",
            [
                '     "summary": summary_for,',
                '     "export": export_for,',
                '+    "{s}": {s}_for,',
                '     "search": search_for,',
                " }}",
            ],
        ),
        "bad": (
            "registry.py",
            "@@ -21,6 +21,7 @@ HANDLERS = {{",
            [
                '     "summary": summary_for,',
                '-    "export": export_for,',
                '+    "{s}": {s}_for,',
                '     "search": search_for,',
                " }}",
            ],
            "the registry line for export is removed, not only the new one added",
        ),
    },
    "Remove": {
        "desc": (
            "Removes {obj}, which has had no callers since the migration last quarter, together "
            "with its entry in the registry and its settings key. No behaviour changes for "
            "anything still in use."
        ),
        "a": (
            "@@ -14,11 +14,3 @@",
            [
                "-def {s}_for(request):",
                "-    rows = load_rows(request.account_id)",
                "-    return {S}(rows=rows)",
                "-",
                "{TOUCH}",
                " def export_for(request):",
            ],
            (
                "-{k}_ENABLED = env_flag('{k}_ENABLED', default=False)",
                "-{k}_ENABLED = env_flag('{k}_ENABLED')",
            ),
        ),
        "b": (
            "registry.py",
            "@@ -21,7 +21,6 @@ HANDLERS = {{",
            [
                '     "summary": summary_for,',
                '-    "{s}": {s}_for,',
                '     "export": export_for,',
                " }}",
            ],
        ),
        "bad": (
            "registry.py",
            "@@ -21,7 +21,5 @@ HANDLERS = {{",
            [
                '     "summary": summary_for,',
                '-    "{s}": {s}_for,',
                '-    "export": export_for,',
                " }}",
            ],
            "the export handler is removed from the registry as well",
        ),
    },
    "Refactor": {
        "desc": (
            "Refactors {obj}: the long build function is split into a loader and a formatter, with "
            "no change in what is returned. The public function keeps its name and signature."
        ),
        "a": (
            "@@ -30,14 +30,12 @@ def build_{s}(account):",
            [
                "-    rows = []",
                "-    for r in fetch(account):",
                "-        if r.active:",
                "-            rows.append(r)",
                "{TOUCH}",
                "     return format_rows(rows)",
            ],
            (
                "+    rows = load_active_rows(account)  # moved out, see below",
                "+    rows = load_active_rows(account)",
            ),
        ),
        "b": (
            None,
            "@@ -52,0 +50,6 @@",
            [
                "+def load_active_rows(account):",
                '+    """Rows of the account that are still active."""',
                "+    return [r for r in fetch(account) if r.active]",
            ],
        ),
        "bad": (
            None,
            "@@ -52,0 +50,6 @@",
            [
                "+def load_active_rows(account):",
                '+    """Rows of the account that are still active."""',
                "+    return [r for r in fetch(account) if not r.active]",
            ],
            "the new loader keeps the rows that are NOT active",
        ),
    },
    "Rename": {
        "desc": (
            "Renames the options of {obj} so that they read the same way everywhere: max_items "
            "becomes limit and skip becomes offset. The old names are still accepted for one "
            "release and log a deprecation notice."
        ),
        "a": (
            "@@ -18,9 +18,13 @@ class {S}Options:",
            [
                "-    max_items: int = 50",
                "-    skip: int = 0",
                "+    limit: int = 50",
                "+    offset: int = 0",
                "{TOUCH}",
            ],
            (
                "+    # max_items and skip are still read in from_dict() below, with a notice",
                "+    # old names: see from_dict()",
            ),
        ),
        "b": (
            None,
            "@@ -40,6 +44,10 @@ def from_dict(d):",
            [
                "+    if 'max_items' in d:",
                "+        notice('max_items is now limit')",
                "+        d['limit'] = d.pop('max_items')",
                "     return {S}Options(**d)",
            ],
        ),
        "bad": (
            None,
            "@@ -40,6 +44,10 @@ def from_dict(d):",
            [
                "+    if 'max_items' in d:",
                "+        notice('max_items is now limit')",
                "+        d['offset'] = d.pop('max_items')",
                "     return {S}Options(**d)",
            ],
            "the old max_items is copied into offset, not limit",
        ),
    },
    "Speed up": {
        "desc": (
            "Speeds up {obj} by fetching the rows in one query where it made one query a row. On "
            "the sample account the page drops from about 40 queries to 2. The output is the same."
        ),
        "a": (
            "@@ -61,9 +61,8 @@ def rows_for(account):",
            [
                "-    out = []",
                "-    for key in keys_for(account):",
                "-        out.append(fetch_one(key))",
                "-    return out",
                "{TOUCH}",
            ],
            (
                "+    return fetch_many(keys_for(account), chunk=CHUNK)",
                "+    return fetch_many(keys_for(account), chunk=500)",
            ),
        ),
        "b": (
            "store.py",
            "@@ -12,0 +13,7 @@",
            [
                "+def fetch_many(keys, chunk):",
                "+    out = []",
                "+    for i in range(0, len(keys), chunk):",
                "+        out.extend(query('id IN %s', keys[i:i + chunk]))",
                "+    return out",
            ],
        ),
        "bad": (
            "store.py",
            "@@ -12,0 +13,7 @@",
            [
                "+def fetch_many(keys, chunk):",
                "+    out = []",
                "+    for i in range(0, len(keys) - 1, chunk):",
                "+        out.extend(query('id IN %s', keys[i:i + chunk]))",
                "+    return out",
            ],
            "the range stops one short, so a last chunk of a single key is never fetched",
        ),
    },
    "Tidy": {
        "desc": (
            "Tidies {obj}: removes two imports nobody uses, sorts the rest and replaces a "
            "hand-written loop with the helper that already exists. No change in behaviour."
        ),
        "a": (
            "@@ -1,9 +1,6 @@",
            ["-import json", "-import os, sys", " import logging", "+import os", "{TOUCH}"],
            ("+from .helpers import first_match", "+from .helpers import first_match  # noqa"),
        ),
        "b": (
            None,
            "@@ -44,8 +41,4 @@ def pick(rows, wanted):",
            [
                "-    for r in rows:",
                "-        if r.kind == wanted:",
                "-            return r",
                "-    return None",
                "+    return first_match(rows, kind=wanted)",
            ],
        ),
        "bad": (
            None,
            "@@ -44,8 +41,5 @@ def pick(rows, wanted):",
            [
                "-    for r in rows:",
                "-        if r.kind == wanted:",
                "-            return r",
                "-    return None",
                "+    print('pick', rows, wanted)",
                "+    return first_match(rows, kind=wanted)",
            ],
            "a leftover print of every row is added",
        ),
    },
    "Document": {
        "desc": (
            "Documents {obj}: a module docstring that says what it is for and what it does not do, "
            "docstrings on the two public functions, and a short section in the handbook. No code "
            "changes."
        ),
        "a": (
            "@@ -1,3 +1,9 @@",
            ['+"""{S}: builds {obj} for one account.', "+", "{TOUCH}", '+"""', " import logging"],
            (
                "+It reads from the store only; it never writes. Callers own caching.",
                "+Read-only. Callers cache.",
            ),
        ),
        "b": (
            "../../docs/handbook/{s}.md",
            "@@ -0,0 +1,6 @@",
            [
                "+# {S}",
                "+",
                "+What it is for, how to call it, and what to do when it is slow.",
                "+See also: the store's own page.",
            ],
        ),
        "bad": (
            "../../docs/handbook/{s}.md",
            "@@ -0,0 +1,6 @@",
            [
                "+# {S}",
                "+",
                "+What it is for, how to call it, and what to do when it is slow.",
                "+TODO(me): fill this in before merging.",
            ],
            "the handbook page still carries a fill-this-in-before-merging note",
        ),
    },
    "Simplify": {
        "desc": (
            "Simplifies {obj}: three nested ifs become one early return and a lookup table. The "
            "cases handled are the same; the table makes the next one a one-line change."
        ),
        "a": (
            "@@ -27,14 +27,9 @@ def rate_for(kind, region):",
            [
                "-    if kind == 'standard':",
                "-        if region == 'north':",
                "-            return 3",
                "-        return 2",
                "{TOUCH}",
                "+    return RATES.get((kind, region), RATES[(kind, None)])",
            ],
            (
                "+    if kind not in KINDS:\n+        raise UnknownKind(kind)",
                "+    if kind not in KINDS:\n+        raise ValueError(kind)",
            ),
        ),
        "b": (
            None,
            "@@ -8,0 +9,6 @@",
            [
                "+RATES = {{",
                "+    ('standard', 'north'): 3,",
                "+    ('standard', None): 2,",
                "+    ('express', None): 5,",
                "+}}",
            ],
        ),
        "bad": (
            None,
            "@@ -8,0 +9,6 @@",
            [
                "+RATES = {{",
                "+    ('standard', 'north'): 3,",
                "+    ('standard', None): 3,",
                "+    ('express', None): 5,",
                "+}}",
            ],
            "the default standard rate is now 3 where the old code returned 2",
        ),
    },
    "Split": {
        "desc": (
            "Splits {obj} into two files: the parsing moves to {s}_parse.py and the rendering "
            "stays where it is. Imports elsewhere are updated; nothing else changes."
        ),
        "a": (
            "@@ -5,22 +5,4 @@",
            [
                "-def parse(raw):",
                "-    fields = raw.split('|')",
                "-    return Record(*fields)",
                "{TOUCH}",
            ],
            (
                "+from .{s}_parse import parse  # kept importable from here",
                "+from .{s}_parse import parse",
            ),
        ),
        "b": (
            "{s}_parse.py",
            "@@ -0,0 +1,6 @@",
            [
                '+"""Parsing for {obj}."""',
                "+from .records import Record",
                "+",
                "+def parse(raw):",
                "+    fields = raw.split('|')",
                "+    return Record(*fields)",
            ],
        ),
        "bad": (
            "{s}_parse.py",
            "@@ -0,0 +1,6 @@",
            [
                '+"""Parsing for {obj}."""',
                "+from .records import Record",
                "+",
                "+def parse(raw):",
                "+    fields = raw.split(',')",
                "+    return Record(*fields)",
            ],
            "the moved parser splits on a comma where the original split on a bar",
        ),
    },
    "Cache": {
        "desc": (
            "Caches {obj} for five minutes an account, since it is rebuilt on every page view and "
            "changes a few times a day at most. The cache is dropped when the account's rows are "
            "written."
        ),
        "a": (
            "@@ -33,6 +33,10 @@ def {s}_for(account):",
            [
                "{TOUCH}",
                "+    hit = cache.get(key)",
                "+    if hit is not None:",
                "+        return hit",
                "     built = build(account)",
                "+    cache.set(key, built, ttl=TTL)",
                "     return built",
            ],
            (
                "+    key = ('{s}', account.id)  # the key write_rows() drops",
                "+    key = ('{s}', account.id)",
            ),
        ),
        "b": (
            "store.py",
            "@@ -70,6 +70,7 @@ def write_rows(account, rows):",
            [
                "     save(account, rows)",
                "+    cache.drop(('{s}', account.id))",
                "     return len(rows)",
            ],
        ),
        "bad": (
            "store.py",
            "@@ -70,6 +70,7 @@ def write_rows(account, rows):",
            [
                "     save(account, rows)",
                "+    cache.drop(('{s}_rows', account.id))",
                "     return len(rows)",
            ],
            (
                "the cache is dropped under another key ('{s}_rows') than the one it is set under, "
                "so a written account keeps its old cached value"
            ),
        ),
    },
    "Log": {
        "desc": (
            "Logs {obj} in the two places where support has asked what happened: when a request is "
            "refused and when a retry gives up. One line each, with the account and the reason, at "
            "info level."
        ),
        "a": (
            "@@ -48,6 +48,7 @@ def handle(request):",
            ["     if not allowed(request):", "{TOUCH}", "         return refuse(request)"],
            (
                (
                    "+        log.info('{s} refused account=%s reason=%s', request.account_id, "
                    "reason(request))"
                ),
                "+        log.info('{s} refused %s %s', request.account_id, reason(request))",
            ),
        ),
        "b": (
            None,
            "@@ -80,6 +81,7 @@ def with_retries(fn, tries):",
            [
                "         except Transient:",
                "             continue",
                "+    log.info('{s} gave up after %s tries', tries)",
                "     raise GaveUp()",
            ],
        ),
        "bad": (
            None,
            "@@ -80,6 +81,7 @@ def with_retries(fn, tries):",
            [
                "         except Transient:",
                "             continue",
                "+    log.info('{s} gave up token=%s', request.auth_token)",
                "     raise GaveUp()",
            ],
            "the new log line writes the request's auth token",
        ),
    },
    "Validate": {
        "desc": (
            "Validates {obj} before it is saved: the amount must be positive and the date not in "
            "the future. A bad value now gets a clear message at once where it used to fail later "
            "in the job."
        ),
        "a": (
            "@@ -22,6 +22,12 @@ def save(form):",
            [
                "+    if form.amount <= 0:",
                "{TOUCH}",
                "+    if form.date > today():",
                "+        raise Invalid('the date cannot be in the future')",
                "     return store.save(form)",
            ],
            (
                "+        raise Invalid('the amount must be more than zero')",
                "+        raise Invalid('amount must be > 0')",
            ),
        ),
        "b": (
            "errors.py",
            "@@ -9,0 +10,4 @@",
            ["+class Invalid(ValueError):", '+    """A value the user can fix; shown as it is."""'],
        ),
        "bad": (
            "errors.py",
            "@@ -9,0 +10,4 @@",
            [
                "+class Invalid(ValueError):",
                '+    """A value the user can fix; shown as it is."""',
                "+    def __str__(self):",
                "+        return ''",
            ],
            "the new error class makes every message an empty string",
        ),
    },
    "Paginate": {
        "desc": (
            "Paginates {obj}: the list used to load every row and now loads a page of 50, with "
            "next and previous links. The total is still shown; it comes from a count query."
        ),
        "a": (
            "@@ -40,7 +40,10 @@ def list_view(request):",
            [
                "-    rows = all_rows(request.account)",
                "{TOUCH}",
                "+    rows = rows_page(request.account, page, PAGE_SIZE)",
                "+    total = count_rows(request.account)",
                "     return render(rows, total=total, page=page)",
            ],
            (
                "+    page = int(request.args.get('page', FIRST_PAGE))",
                "+    page = int(request.args.get('page', 1))",
            ),
        ),
        "b": (
            "store.py",
            "@@ -55,0 +56,4 @@",
            [
                "+def rows_page(account, page, size):",
                "+    return query_rows(account, offset=(page - 1) * size, limit=size)",
            ],
        ),
        "bad": (
            "store.py",
            "@@ -55,0 +56,4 @@",
            [
                "+def rows_page(account, page, size):",
                "+    return query_rows(account, offset=page * size, limit=size)",
            ],
            "the offset is page times size, so the first page's rows are skipped",
        ),
    },
    "Deprecate": {
        "desc": (
            "Deprecates {obj}: calling it still works and now logs a notice naming the "
            "replacement. The handbook page says when it goes away (two releases from now)."
        ),
        "a": (
            "@@ -12,6 +12,8 @@ def {s}_for(account):",
            [
                "{TOUCH}",
                "+    notice('{s}_for() is deprecated; use summary_for()')",
                "     return _build(account)",
            ],
            (
                '+    """Deprecated: use summary_for(). Goes away two releases from now."""',
                '+    """Deprecated."""',
            ),
        ),
        "b": (
            "../../docs/handbook/deprecations.md",
            "@@ -4,3 +4,4 @@",
            [
                " | name | use this | goes away |",
                " |---|---|---|",
                "+| {s}_for | summary_for | in two releases |",
            ],
        ),
        "bad": (
            "../../docs/handbook/deprecations.md",
            "@@ -4,3 +4,4 @@",
            [
                " | name | use this | goes away |",
                " |---|---|---|",
                "+| {s}_for | summary_for | gone already |",
            ],
            (
                "the handbook says it is gone already, while the code and the description keep it "
                "for two releases"
            ),
        ),
    },
    "Bump": {
        "desc": (
            "Bumps the library behind {obj} from 2.3 to 2.4, which fixes the slow start we have "
            "been seeing. The one call whose argument was renamed in 2.4 is updated."
        ),
        "a": (
            "../../requirements.txt",
            "@@ -17,7 +17,7 @@",
            [" requests-cache==1.2.1", "-tabulib==2.3.4", "{TOUCH}", " urllib3==2.2.3"],
            ("+tabulib==2.4.1", "+tabulib==2.4.0"),
        ),
        "b": (
            None,
            "@@ -31,7 +31,7 @@ def load(path):",
            [
                "-    return tabulib.read(path, strict_mode=True)",
                "+    return tabulib.read(path, strict=True)",
            ],
        ),
        "bad": (
            None,
            "@@ -31,7 +31,7 @@ def load(path):",
            ["-    return tabulib.read(path, strict_mode=True)", "+    return tabulib.read(path)"],
            "the strict flag is dropped in the updated call, not renamed",
        ),
    },
    "Move": {
        "desc": (
            "Moves {obj} from the web package to the shared one, because the nightly job needs it "
            "too. The old import path keeps working through a one-line shim."
        ),
        "a": (
            "../web/{s}.py",
            "@@ -1,40 +1,2 @@",
            ["-def {s}_for(account):", "-    ...", "{TOUCH}"],
            (
                "+from shared.{s} import {s}_for  # shim: the old import path keeps working",
                "+from shared.{s} import {s}_for",
            ),
        ),
        "b": (
            "../shared/{s}.py",
            "@@ -0,0 +1,5 @@",
            [
                '+"""{S}, shared by the web app and the nightly job."""',
                "+from shared.store import load_rows",
                "+from shared.summaries import summarise",
                "+",
                "+def {s}_for(account):",
                "+    return summarise(load_rows(account.id))",
            ],
        ),
        "bad": (
            "../shared/{s}.py",
            "@@ -0,0 +1,5 @@",
            [
                '+"""{S}, shared by the web app and the nightly job."""',
                "+from shared.store import load_rows",
                "+from shared.summaries import summarise",
                "+",
                "+def {s}_for(account):",
                "+    import pdb; pdb.set_trace()",
                "+    return summarise(load_rows(account.id))",
            ],
            "a debugger breakpoint is left in the moved function",
        ),
    },
    "Retry": {
        "desc": (
            "Retries {obj} when the upstream answers with a temporary error: up to three tries "
            "with a short wait between them. Anything else still fails at once, as before."
        ),
        "a": (
            "@@ -26,5 +26,12 @@ def call_upstream(request):",
            [
                "-    return send(request)",
                "{TOUCH}",
                "+        try:",
                "+            return send(request)",
                "+        except Temporary:",
                "+            wait(0.2 * (attempt + 1))",
                "+    raise GaveUp(request)",
            ],
            ("+    for attempt in range(TRIES):", "+    for attempt in range(3):"),
        ),
        "b": ("settings.py", "@@ -14,3 +14,4 @@", [" TIMEOUT_S = 10", "+TRIES = 3"]),
        "bad": (
            "settings.py",
            "@@ -14,3 +14,4 @@",
            [" TIMEOUT_S = 10", "+TRIES = 300"],
            "the number of tries is set to 300 where the description says three",
        ),
    },
    "Batch": {
        "desc": (
            "Batches {obj}: writes go out in groups of 100 where each used to be its own call. A "
            "group is flushed when it is full and once more at the end, so nothing is left behind."
        ),
        "a": (
            "@@ -37,6 +37,13 @@ def write_all(items):",
            [
                "-    for it in items:",
                "-        write_one(it)",
                "+    group = []",
                "+    for it in items:",
                "+        group.append(it)",
                "{TOUCH}",
                "+            write_many(group)",
                "+            group = []",
            ],
            ("+        if len(group) >= GROUP_SIZE:", "+        if len(group) == 100:"),
        ),
        "b": (None, "@@ -50,0 +51,3 @@", ["+    if group:", "+        write_many(group)"]),
        "bad": (
            None,
            "@@ -50,0 +51,3 @@",
            ["+    return None"],
            "the last, partly filled group is never written (there is no flush at the end)",
        ),
    },
}


def build(title: str, rng: Any) -> dict[str, Any]:
    """Everything shown of a pull request with this title, in its later and its earlier version, and
    whether it carries a small real problem."""
    verb = next(v for v in sorted(KINDS, key=len, reverse=True) if title.startswith(v + " "))
    n = names(title[len(verb) + 1 :])
    k = KINDS[verb]
    main = rng.choice(PATHS).format(pkg=rng.choice(PKGS), **n)
    folder = main.rsplit("/", 1)[0]
    problem = rng.random() < 0.2
    fmt = lambda s: s.format(**n)  # noqa: E731

    def header(h, body):
        """The hunk header with its two counts computed from the lines shown (the start numbers and
        the trailing name are the template's)."""
        m = re.match(r"@@ -(\d+),\d+ \+(\d+),\d+ @@(.*)", h)
        old_n = sum(1 for x in body if x[:1] in (" ", "-"))
        new_n = sum(1 for x in body if x[:1] in (" ", "+"))
        a0 = 0 if old_n == 0 else max(1, int(m.group(1)))
        return "@@ -%d,%d +%s,%d @@%s" % (
            a0,
            old_n,
            m.group(2) if new_n else "0",
            new_n,
            m.group(3),
        )

    def hunk(spec, touch):
        suffix, hdr, lines = spec if len(spec) == 3 else (None, *spec)
        path = main if suffix is None else (folder + "/" + fmt(suffix)).replace("/./", "/")
        while "/../" in path:
            path = re.sub(r"[^/]+/\.\./", "", path, count=1)
        body = []
        for ln in lines:
            body.extend((touch if ln == "{TOUCH}" else fmt(ln)).split("\n"))
        return "--- a/%s\n+++ b/%s\n%s\n%s" % (path, path, header(fmt(hdr), body), "\n".join(body))

    a = k["a"]
    a_spec, pair = a[:-1], a[-1]
    later, earlier = pair if rng.random() < 0.5 else pair[::-1]
    b_spec = k["bad"][:-1] if problem else k["b"]
    versions = {}
    for name, touch in (("new", later), ("old", earlier)):
        versions[name] = "\n".join([hunk(a_spec, fmt(touch)), hunk(b_spec, "")])
    return {
        "description": fmt(k["desc"]),
        "diff_new": versions["new"],
        "diff_old": versions["old"],
        "problem": fmt(k["bad"][-1]) if problem else None,
        "kind": verb,
        "later_form": pair.index(later),
    }
