"""Agents, RAG and Evals: a captioned visual tour of agent-rag-evals-playground.

Render everything:      python render.py            (see video/README.md)
Render one chapter:     manim -ql agent_rag_evals.py Ch3Ingest

Every chapter is a plain function `ch_*(scene)`, so it runs inside its own Scene class (fast
iteration) and inside FullVideo (the final cut). The video is silent by design: the on-screen
captions carry the explanation, so it also works muted on GitHub.
"""
# Manim's API is used through `from manim import *`, its standard idiom.
# ruff: noqa: F403, F405

from style import *


# ============================================================================ 0. title
def ch_title(s):
    title = T("Agents · RAG · Evals", 76, FG, bold=True).move_to(UP * 1.45)
    sub = T("a visual tour of agent-rag-evals-playground", 32, MUTED).next_to(title, DOWN, buff=0.3)
    stages = [
        ("LangChain", "vs LangGraph", PURPLE),
        ("RAG agent", "on a document", ORANGE),
        ("Memory and", "grounding", TEAL),
        ("Evals", "measure it", GREEN),
    ]
    cards = VGroup(*[card(a, w=2.7, h=1.25, color=c, size=26, sub=b) for a, b, c in stages])
    cards.arrange(RIGHT, buff=0.55).move_to(DOWN * 0.95)
    links = VGroup(*[arr(cards[i].get_right(), cards[i + 1].get_left(), MUTED, buff=0.05) for i in range(3)])

    s.play(Write(title), run_time=1.4)
    s.play(FadeIn(sub, shift=UP * 0.2), run_time=0.6)
    s.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in cards], lag_ratio=0.25), run_time=1.6)
    s.play(LaggedStart(*[GrowArrow(a) for a in links], lag_ratio=0.2), run_time=0.8)
    say(s, "Build an agent that answers from a document,|then measure whether you can trust it.", hold=2.4)


# ============================================================================ 1. problem
def _handbook_card():
    frame = RoundedRectangle(
        width=5.4, height=4.7, corner_radius=0.2,
        stroke_color=ORANGE, stroke_width=3, fill_color=PANEL, fill_opacity=1,
    )
    head = VGroup(
        doc_icon(ORANGE, 0.5, 0.65),
        VGroup(T("Employee Handbook", 28, FG, bold=True), T("Harbor Coffee Co. (sample)", 22, MUTED))
        .arrange(DOWN, buff=0.06, aligned_edge=LEFT),
    ).arrange(RIGHT, buff=0.3)

    time_off = VGroup(
        T("Time off", 24, YELLOW, bold=True),
        T("Employees receive 6 paid", 22, FG),
        T("sick days per year.", 22, FG),
    ).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    time_off_box = SurroundingRectangle(time_off, color=YELLOW, buff=0.15, corner_radius=0.1)
    time_off_box.set_fill(YELLOW, 0.1)
    time_off_group = VGroup(time_off_box, time_off)

    others = [T(name, 24, MUTED) for name in ["Working hours", "Dress code", "Tips and pay", "Equipment and safety"]]
    body = VGroup(head, others[0], time_off_group, *others[1:]).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    body.scale_to_fit_height(frame.height - 0.6).move_to(frame)
    return VGroup(frame, body), time_off_group


def ch_problem(s):
    header = chapter_header(1, "Why this project?")
    doc, time_off = _handbook_card()
    doc.move_to(LEFT * 3.7 + DOWN * 0.1)

    ask = VGroup(chip("You", YELLOW), bubble(["How many paid sick days", "do I get?"], YELLOW, w=5.6))
    ask.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    guess = VGroup(chip("LLM alone: never saw the handbook", RED), bubble(["12 paid sick days a year."], RED, w=5.6))
    guess.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    grounded_bubble = bubble(["6 paid sick days per year."], GREEN, w=5.6)
    source = T("source: handbook, “Time off”", 20, MUTED)
    grounded = VGroup(chip("Agent that searches the document", GREEN), grounded_bubble, source)
    grounded.arrange(DOWN, buff=0.1, aligned_edge=LEFT)

    column = VGroup(ask, guess, grounded).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    column.move_to(RIGHT * 3.75 + DOWN * 0.05)

    wrong_mark = cross_icon().next_to(guess[1], RIGHT, buff=-0.55).shift(UP * 0.0)
    right_mark = check_icon().next_to(grounded[1], RIGHT, buff=-0.55)

    s.play(FadeIn(header), run_time=0.6)
    say(s, "You have a document: an employee handbook.", FadeIn(doc, shift=RIGHT * 0.4), hold=1.2)
    say(s, "You ask it a question.", FadeIn(ask, shift=LEFT * 0.4), hold=1.0)
    say(
        s, "A plain LLM never saw the handbook, so it guesses.|Fluent. Confident. Wrong.",
        FadeIn(guess, shift=LEFT * 0.4), hold=1.4,
    )
    s.play(Create(wrong_mark), run_time=0.4)
    s.play(glow(guess[1], RED), run_time=0.8)

    link = CurvedArrow(
        time_off[0].get_right() + RIGHT * 0.5, grounded_bubble.get_left() + LEFT * 0.05,
        angle=-TAU / 6, color=GREEN, stroke_width=4,
    )
    say(
        s, "An agent that searches the document can answer from it.",
        Indicate(time_off, color=YELLOW, scale_factor=1.05), FadeIn(grounded, shift=LEFT * 0.4), Create(link),
        hold=0.6,
    )
    s.play(Create(right_mark), run_time=0.4)
    s.wait(1.6)

    clear_caption(s)
    fade_all(s)
    question = VGroup(
        T("Can we build an agent that", 42, FG),
        T("answers from the document…", 42, FG),
        T("and PROVE it?", 62, YELLOW, bold=True),
    ).arrange(DOWN, buff=0.3)
    s.play(FadeIn(question, shift=UP * 0.3), run_time=0.8)
    s.wait(2.4)
    say(s, "That is this repo: build the agent, then measure it.", hold=2.0)


# ============================================================================ 2. LangChain vs LangGraph
def ch_stack(s):
    header = chapter_header(2, "LangChain vs LangGraph")
    left_panel = RoundedRectangle(
        width=6.5, height=4.9, corner_radius=0.22,
        stroke_color=BLUE, stroke_width=3, fill_color=PANEL, fill_opacity=1,
    ).move_to(LEFT * 3.6 + UP * 0.15).set_z_index(-2)
    right_panel = left_panel.copy().set_stroke(PURPLE).move_to(RIGHT * 3.6 + UP * 0.15)

    # ---- LangChain: a loop
    lc_title = VGroup(T("LangChain", 34, BLUE, bold=True), T("create_agent(...)", 22, MUTED, mono=True))
    lc_title.arrange(RIGHT, buff=0.3).move_to(left_panel.get_top() + DOWN * 0.5)
    tools = card("Tools", w=1.5, h=0.8, color=ORANGE).move_to(LEFT * 5.75 + UP * 0.6)
    model = card("Chat model", w=2.0, h=0.8, color=BLUE).move_to(LEFT * 3.5 + UP * 0.6)
    final = chip("answer", GREEN).move_to(LEFT * 1.35 + UP * 0.6)
    go = CurvedArrow(model.get_top(), tools.get_top(), angle=TAU / 8, color=MUTED, stroke_width=3)
    back = CurvedArrow(tools.get_bottom(), model.get_bottom(), angle=TAU / 8, color=MUTED, stroke_width=3)
    to_final = arr(model.get_right(), final.get_left(), GREEN, buff=0.06)
    go_label = T("asks for a tool", 20, MUTED).next_to(go, UP, buff=0.08)
    back_label = T("result goes back", 20, MUTED).next_to(back, DOWN, buff=0.08)
    lc_note = T("repeat until the model answers", 22, FG).move_to(LEFT * 3.6 + DOWN * 0.9)
    lc_tags = chip("ready-made loop · middleware · memory", BLUE).move_to(LEFT * 3.6 + DOWN * 1.7)

    # ---- LangGraph: a drawn flow
    lg_title = VGroup(T("LangGraph", 34, PURPLE, bold=True), T("StateGraph(...)", 22, MUTED, mono=True))
    lg_title.arrange(RIGHT, buff=0.3).move_to(right_panel.get_top() + DOWN * 0.5)
    start = Dot(RIGHT * 0.95 + UP * 0.6, radius=0.13, color=PURPLE)
    start_label = T("START", 20, MUTED).next_to(start, DOWN, buff=0.1)
    classify = card("classify", w=1.3, h=0.8, color=PURPLE).move_to(RIGHT * 2.2 + UP * 0.6)
    refund = card("refund", w=1.3, h=0.8, color=BLUE).move_to(RIGHT * 3.95 + UP * 1.25)
    faq = card("faq", w=1.3, h=0.8, color=BLUE).move_to(RIGHT * 3.95 + DOWN * 0.05)
    approve = card("approve", w=1.4, h=0.8, color=YELLOW).move_to(RIGHT * 5.95 + UP * 1.25)
    end = VGroup(Circle(radius=0.34, stroke_color=PURPLE, stroke_width=3, fill_color=PANEL, fill_opacity=1),
                 T("END", 20, FG)).move_to(RIGHT * 5.95 + DOWN * 0.05)
    flows = VGroup(
        arr(start.get_center(), classify.get_left(), MUTED, buff=0.12),
        arr(classify.get_right(), refund.get_left(), MUTED),
        arr(classify.get_right(), faq.get_left(), MUTED),
        arr(refund.get_right(), approve.get_left(), MUTED),
        arr(approve.get_bottom(), end.get_top(), MUTED),
        arr(faq.get_right(), end.get_left(), MUTED),
    )
    state_label = T("shared state", 20, MUTED).move_to(RIGHT * 3.6 + DOWN * 0.8)
    state_chips = VGroup(*[chip(n, PURPLE) for n in ["messages", "category", "approved"]])
    state_chips.arrange(RIGHT, buff=0.25).move_to(RIGHT * 3.6 + DOWN * 1.25)
    lg_tags = chip("your nodes · branches · loops · pauses", PURPLE).move_to(RIGHT * 3.6 + DOWN * 1.85)

    s.play(FadeIn(header), FadeIn(left_panel), FadeIn(right_panel), run_time=0.9)

    # LangChain loop
    s.play(FadeIn(lc_title), FadeIn(model), FadeIn(tools), run_time=0.8)
    say(
        s, "LangChain: a ready-made loop.|The model asks for a tool, your code runs it, repeat.",
        Create(go), Create(back), FadeIn(go_label), FadeIn(back_label), hold=0.3,
    )
    dot = Dot(color=YELLOW, radius=0.11).move_to(model.get_top()).set_z_index(-1)
    s.add(dot)
    for _ in range(2):
        s.play(MoveAlongPath(dot, ArcBetweenPoints(model.get_top(), tools.get_top(), angle=TAU / 8)),
               run_time=0.9, rate_func=smooth)
        s.play(glow(tools, ORANGE, run_time=0.5))
        s.play(MoveAlongPath(dot, ArcBetweenPoints(tools.get_bottom(), model.get_bottom(), angle=TAU / 8)),
               run_time=0.9, rate_func=smooth)
        s.play(glow(model, BLUE, run_time=0.5), dot.animate.move_to(model.get_top()))
    s.play(FadeOut(dot), FadeIn(final, shift=LEFT * 0.15), Create(to_final), FadeIn(lc_note), FadeIn(lc_tags),
           run_time=0.8)

    # LangGraph flow
    s.play(FadeIn(lg_title), run_time=0.5)
    say(
        s, "LangGraph: you draw the flow.|Nodes read and write one shared state.",
        FadeIn(start), FadeIn(start_label),
        LaggedStart(*[FadeIn(m, shift=RIGHT * 0.15) for m in (classify, refund, faq, approve, end)], lag_ratio=0.15),
        LaggedStart(*[Create(f) for f in flows], lag_ratio=0.15),
        FadeIn(state_label), FadeIn(state_chips), FadeIn(lg_tags),
        hold=0.4, run_time=1.6,
    )
    walker = Dot(color=YELLOW, radius=0.11).move_to(start).set_z_index(-1)
    s.add(walker)
    s.play(walker.animate.move_to(classify.get_left()), run_time=0.5)
    s.play(walker.animate.move_to(classify.get_right()), glow(classify, PURPLE), Indicate(state_chips[1], color=YELLOW),
           run_time=0.8)
    s.play(walker.animate.move_to(refund.get_left()), run_time=0.5)
    s.play(walker.animate.move_to(refund.get_right()), glow(refund, BLUE), run_time=0.8)
    s.play(walker.animate.move_to(approve.get_left()), run_time=0.5)
    pause = pause_icon().move_to(approve.get_corner(UR) + DOWN * 0.02 + LEFT * 0.02)
    s.play(glow(approve, YELLOW), FadeIn(pause, scale=1.5), run_time=0.8)
    say(s, "Branch, loop, run in parallel, pause for a human, resume later.", hold=1.2)
    s.play(FadeOut(pause), walker.animate.move_to(approve.get_bottom()), Indicate(state_chips[2], color=YELLOW),
           run_time=0.6)
    s.play(walker.animate.move_to(end.get_center()), run_time=0.5)
    s.play(FadeOut(walker), run_time=0.3)

    say(
        s, "Start with create_agent. Move to LangGraph|to draw the flow, pause, or run in parallel.",
        hold=3.2,
    )


# ============================================================================ 3. ingestion
def ch_ingest(s):
    header = chapter_header(3, "Preparing the document")
    spec = [("Document", ORANGE), ("Loader", ORANGE), ("Splitter", ORANGE), ("Embeddings", BLUE), ("Vector store", TEAL)]
    xs = [-5.2, -2.6, 0.0, 2.6, 5.2]
    pipe = VGroup(*[card(t, w=2.15, h=0.75, color=c).move_to(RIGHT * x + UP * 2.35) for (t, c), x in zip(spec, xs)])
    pipe_links = VGroup(*[arr(pipe[i].get_right(), pipe[i + 1].get_left(), MUTED, buff=0.04) for i in range(4)])

    def light(*indexes):
        return [pipe[i][0].animate.set_fill(spec[i][1], 0.28) for i in indexes]

    s.play(FadeIn(header), LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in pipe], lag_ratio=0.12),
           LaggedStart(*[GrowArrow(a) for a in pipe_links], lag_ratio=0.12), run_time=1.4)

    # ---- load + split
    strip = RoundedRectangle(width=9.6, height=0.75, corner_radius=0.12, stroke_color=ORANGE, stroke_width=2,
                             fill_color=PANEL, fill_opacity=1).move_to(UP * 1.2)
    widths = [0.6, 0.9, 0.45, 0.75, 1.0, 0.5, 0.8, 0.65]
    bars = VGroup()
    for y in (0.12, -0.12):
        cursor = strip.get_left()[0] + 0.25
        k = 0
        while cursor < strip.get_right()[0] - 1.0:
            w = widths[k % len(widths)]
            bars.add(Rectangle(width=w, height=0.09, stroke_width=0, fill_color=MUTED, fill_opacity=0.55)
                     .move_to(RIGHT * (cursor + w / 2) + UP * (1.2 + y)))
            cursor += w + 0.14
            k += 1
    strip_label = T("the handbook text, as one long string", 20, MUTED).next_to(strip, DOWN, buff=0.1)

    starts, sizes = [-4.8, -1.92, 0.96, 3.84], [3.6, 3.6, 3.6, 0.96]
    rows_y = [-0.2, -0.75, -1.3, -1.85]
    windows, labels = VGroup(), VGroup()
    for k, (x0, w, y) in enumerate(zip(starts, sizes, rows_y)):
        win = Rectangle(width=w, height=0.42, stroke_color=ORANGE, stroke_width=2, fill_color=ORANGE, fill_opacity=0.22)
        win.move_to(RIGHT * (x0 + w / 2) + UP * y)
        windows.add(win)
        text = T(f"chunk {k + 1}", 20, FG)
        text.next_to(win, RIGHT, buff=0.12) if k == 3 else text.move_to(win.get_left() + RIGHT * 0.65)
        labels.add(text)
    overlaps = VGroup()
    for k in range(3):
        x0, x1 = starts[k + 1], starts[k] + sizes[k]
        for y in (rows_y[k], rows_y[k + 1]):
            overlaps.add(Rectangle(width=x1 - x0, height=0.42, stroke_width=0, fill_color=YELLOW, fill_opacity=0.55)
                         .move_to(RIGHT * ((x0 + x1) / 2) + UP * y))
    measure = DoubleArrow(RIGHT * starts[0] + UP * 0.28, RIGHT * (starts[0] + 3.6) + UP * 0.28,
                          buff=0, color=YELLOW, stroke_width=3, tip_length=0.16)
    measure_label = T("chunk_size = 500 characters", 20, YELLOW)
    measure_back = Rectangle(width=measure_label.width + 0.3, height=0.32, stroke_width=0, fill_color=BG, fill_opacity=1)
    measure_tag = VGroup(measure_back, measure_label).move_to(measure)
    legend_box = Rectangle(width=0.3, height=0.22, stroke_width=0, fill_color=YELLOW, fill_opacity=0.55)
    legend = VGroup(legend_box, T("overlap = 100 characters shared with the next chunk", 20, MUTED))
    legend.arrange(RIGHT, buff=0.2).move_to(DOWN * 2.4)

    say(
        s, "Start-up, done once: load the file,|then split it into chunks.",
        *light(0, 1), FadeIn(strip), FadeIn(bars), FadeIn(strip_label), hold=0.6,
    )
    say(
        s, "Chunks overlap, so an answer is never cut in half.",
        *light(2), LaggedStart(*[FadeIn(w, shift=DOWN * 0.15) for w in windows], lag_ratio=0.2),
        FadeIn(labels), run_time=1.4, hold=0.3,
    )
    s.play(FadeIn(overlaps), Create(measure), FadeIn(measure_tag), FadeIn(legend), run_time=0.9)
    s.wait(1.8)
    s.play(FadeOut(VGroup(strip, bars, strip_label, windows, labels, overlaps, measure, measure_tag, legend)), run_time=0.7)

    # ---- embed + store
    space = RoundedRectangle(width=9.8, height=3.5, corner_radius=0.2, stroke_color=BLUE, stroke_width=2,
                             fill_color=PANEL, fill_opacity=1).move_to(DOWN * 0.35)
    space_label = T("meaning space (a 2-D sketch of the embedding numbers)", 20, MUTED).next_to(space, UP, buff=0.12)
    topics = {
        "sick days": (-1.9, 0.45, LEFT), "vacation days": (-0.7, 0.7, RIGHT), "working hours": (-0.4, -1.05, RIGHT),
        "tips and pay": (3.0, -1.1, DOWN), "equipment safety": (3.6, -0.3, DOWN),
    }
    dots, tags = VGroup(), VGroup()
    for name, (x, y, side) in topics.items():
        dot = Dot(RIGHT * x + UP * y, radius=0.14, color=ORANGE)
        dots.add(dot)
        tags.add(T(name, 20, FG).next_to(dot, side, buff=0.12))
    say(
        s, "Embeddings turn each chunk into numbers.|Similar meaning → nearby numbers.",
        *light(3), FadeIn(space), FadeIn(space_label), LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.15),
        FadeIn(tags), run_time=1.4, hold=1.2,
    )
    target = LEFT * 1.9 + DOWN * 0.5
    star = Star(n=5, outer_radius=0.24, inner_radius=0.1, color=YELLOW, fill_opacity=1, stroke_width=0)
    star.move_to(target).set_z_index(2)
    query = T("paid sick days?", 22, YELLOW, bold=True).next_to(star, LEFT, buff=0.2)
    say(
        s, "The vector store keeps them. A question is embedded too,|and the closest chunks come back.",
        *light(4), GrowFromCenter(star), FadeIn(query), hold=0.3,
    )
    s.play(Flash(star, color=YELLOW, line_length=0.2, flash_radius=0.6), run_time=0.7)
    near = [dots[0], dots[1], dots[2]]
    near_lines = VGroup(*[DashedLine(target, d.get_center(), color=GREEN, stroke_width=3) for d in near])
    s.play(*[d.animate.set_color(GREEN).scale(1.35) for d in near], Create(near_lines), run_time=0.9)
    k_label = VGroup(T("the 3 closest", 22, GREEN, bold=True), T("go to the model", 22, GREEN, bold=True))
    k_label.arrange(DOWN, buff=0.06, aligned_edge=LEFT).move_to(RIGHT * 3.5 + UP * 0.85)
    s.play(FadeIn(k_label, shift=UP * 0.15), run_time=0.6)
    s.wait(2.2)


# ============================================================================ 4. ask a question
def _message(columns, y, src, dst, label, color=FG, dashed=False, size=20):
    a = RIGHT * columns[src] + UP * y
    b = RIGHT * columns[dst] + UP * y
    line = arr(a, b, color, width=3, buff=0.0, dashed=dashed)
    text = T(label, size, color)
    pad = Rectangle(width=text.width + 0.16, height=0.3, stroke_width=0, fill_color=BG, fill_opacity=0.92)
    text_group = VGroup(pad, text).move_to((a + b) / 2 + UP * 0.2)
    return VGroup(line, text_group)


def ch_ask(s):
    header = chapter_header(4, "Asking a question")
    actors = [("You", YELLOW), ("Agent", BLUE), ("Chat model", BLUE), ("Search tool", ORANGE), ("Vector store", TEAL)]
    cols = [-5.6, -2.8, 0.0, 2.8, 5.6]
    boxes = VGroup(*[card(n, w=2.1, h=0.7, color=c, size=22).move_to(RIGHT * x + UP * 2.4)
                     for (n, c), x in zip(actors, cols)])
    lifelines = VGroup(*[DashedLine(RIGHT * x + UP * 2.02, RIGHT * x + DOWN * 2.35, dash_length=0.12,
                                    color=BORDER, stroke_width=2) for x in cols])
    ys = [1.65 - 0.46 * i for i in range(9)]
    msgs = [
        (0, 1, "ask", FG, False),
        (1, 2, "question + tools", FG, False),
        (2, 1, "call search_document", YELLOW, False),
        (1, 3, "run the search", FG, False),
        (3, 4, "3 closest chunks?", FG, False),
        (4, 1, "3 passages + page", ORANGE, True),
        (1, 2, "question + passages", FG, False),
        (2, 1, "answer", BLUE, True),
        (1, 0, "6 paid sick days per year", GREEN, True),
    ]
    arrows = [_message(cols, y, *m) for y, m in zip(ys, msgs)]

    s.play(FadeIn(header), LaggedStart(*[FadeIn(b, shift=DOWN * 0.2) for b in boxes], lag_ratio=0.1),
           Create(lifelines), run_time=1.3)
    say(s, "Agentic RAG: the model decides when to search.", hold=0.8)

    callout = T("← the MODEL decides to search", 22, YELLOW, bold=True).move_to(RIGHT * 3.7 + UP * (ys[2] + 0.05))
    notes = {
        0: None,
        2: callout,
    }
    captions = {
        0: "You ask a question.",
        1: "The agent sends it to the model, with the tool list.",
        2: "The model does not answer yet. It asks for the search tool.",
        3: "The agent runs the tool…",
        4: "…which asks the vector store for the closest chunks.",
        5: "3 passages come back, with page numbers if any.",
        6: "The agent passes the question and passages to the model.",
        7: "Now the model answers, using only what it was given.",
        8: "The answer reaches you.",
    }
    for i, m in enumerate(arrows):
        extra = [FadeIn(notes[i], shift=LEFT * 0.2)] if notes.get(i) is not None else []
        say(s, captions[i], Create(m[0]), FadeIn(m[1]), *extra, hold=0.55 if i < 8 else 1.2, run_time=0.75)
        if i == 2:
            s.wait(0.8)

    clear_caption(s)
    fade_all(s)

    # ---- the real run
    header2 = chapter_header(4, "Asking a question")
    term = RoundedRectangle(width=12.4, height=3.5, corner_radius=0.2, stroke_color=BORDER, stroke_width=2,
                            fill_color="#010409", fill_opacity=1).move_to(UP * 0.1)
    rows = [
        ("You:", "How many paid sick days do employees receive per year?", FG),
        ("", "(searching for: number of paid sick days employees receive per year)", YELLOW),
        ("Agent:", "Employees receive 6 paid sick days per year.", GREEN),
        None,
        ("You:", "Who is the CEO of Harbor Coffee Co.?", FG),
        ("", "(searching for: CEO of Harbor Coffee Co. name)", YELLOW),
        ("Agent:", "I couldn't find the CEO's name in the document.", GREEN),
    ]
    # One label column and one message column; leading spaces would be ignored by Text alignment.
    label_x = term.get_left()[0] + 0.35
    message_x = label_x + 1.05
    lines = []
    for i, row in enumerate(rows):
        y = term.get_top()[1] - 0.5 - i * 0.44
        row_mobs = VGroup()
        if row:
            label, message, color = row
            if label:
                row_mobs.add(T(label, 20, MUTED, mono=True).move_to(RIGHT * label_x + UP * y, aligned_edge=LEFT))
            row_mobs.add(T(message, 20, color, mono=True).move_to(RIGHT * message_x + UP * y, aligned_edge=LEFT))
        lines.append(row_mobs)
    badge1 = VGroup(check_icon(), T("answered from the document", 24, GREEN, bold=True)).arrange(RIGHT, buff=0.25)
    badge2 = VGroup(check_icon(), T("refused: the fact is not in it", 24, GREEN, bold=True)).arrange(RIGHT, buff=0.25)
    badges = VGroup(badge1, badge2).arrange(RIGHT, buff=0.9).move_to(DOWN * 2.2)

    s.play(FadeIn(header2), FadeIn(term), run_time=0.7)
    say(s, "A real run against Azure OpenAI (the app in doc_qa_agent/).", hold=0.5)
    for k in (0, 1, 2):
        s.play(FadeIn(lines[k], shift=RIGHT * 0.15), run_time=0.7)
    s.wait(0.6)
    s.play(FadeIn(badge1, shift=UP * 0.15), run_time=0.5)
    for k in (4, 5, 6):
        s.play(FadeIn(lines[k], shift=RIGHT * 0.15), run_time=0.7)
    say(s, "It searched both times, and the missing fact got a refusal,|not a guess.",
        FadeIn(badge2, shift=UP * 0.15), hold=2.6)


# ============================================================================ 5. memory
def ch_memory(s):
    header = chapter_header(5, "Memory")
    panels, containers, code_labels = [], [], []
    spec = [
        (-3.6, "InMemorySaver", "lives in RAM", ORANGE, "checkpointer=InMemorySaver()"),
        (3.6, "SqliteSaver / PostgresSaver", "lives in a database", TEAL, "checkpointer=SqliteSaver(...)"),
    ]
    icons = [ram_icon(ORANGE), db_icon(TEAL, 0.7, 0.8)]
    result_slots = []
    for (x, name, sub, color, code), icon in zip(spec, icons):
        panel = RoundedRectangle(width=6.5, height=4.55, corner_radius=0.22, stroke_color=color, stroke_width=3,
                                 fill_color=PANEL, fill_opacity=1).move_to(RIGHT * x + UP * 0.12)
        title = VGroup(T(name, 28, color, bold=True), T(sub, 22, MUTED)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        title.move_to(panel.get_top() + DOWN * 0.7 + LEFT * 0.5)
        fit(title, 4.7).align_to(panel.get_left() + RIGHT * 0.4, LEFT)
        icon.move_to(panel.get_corner(UR) + LEFT * 0.75 + DOWN * 0.7)
        container = RoundedRectangle(width=5.6, height=1.55, corner_radius=0.16, stroke_color=color, stroke_width=2,
                                     fill_color=BG, fill_opacity=1).move_to(RIGHT * x + UP * 0.1)
        thread = T("thread A", 20, MUTED).move_to(container.get_corner(UL) + RIGHT * 0.55 + DOWN * 0.25)
        code_label = T(code, 20, MUTED, mono=True).move_to(RIGHT * x + DOWN * 1.8)
        panels.append(VGroup(panel, title, icon, container, thread, code_label))
        containers.append(container)
        code_labels.append(code_label)
        result_slots.append(RIGHT * x + DOWN * 1.1)

    def question(n, x_center, y=-0.02):
        slot = RIGHT * (x_center + (n - 2) * 1.75) + UP * y
        return bubble([f"Q{n}"], YELLOW, w=1.3, size=22).move_to(slot)

    def result(text, color, slot):
        return T(text, 26, color, bold=True).move_to(slot)

    s.play(FadeIn(header), FadeIn(panels[0]), FadeIn(panels[1]), run_time=1.0)
    say(s, "Memory = a checkpointer + a thread_id.|Same thread: it remembers earlier questions.", hold=0.8)

    left_q = [question(1, -3.6), question(2, -3.6), question(3, -3.6)]
    right_q = [question(1, 3.6), question(2, 3.6), question(3, 3.6)]
    r_left = result("the model sees 1 question", FG, result_slots[0])
    r_right = result("the model sees 1 question", FG, result_slots[1])
    s.play(FadeIn(left_q[0], shift=DOWN * 0.3), FadeIn(right_q[0], shift=DOWN * 0.3), FadeIn(r_left), FadeIn(r_right),
           run_time=0.8)
    s.wait(0.5)
    r_left2 = result("the model sees 2 questions", FG, result_slots[0])
    r_right2 = result("the model sees 2 questions", FG, result_slots[1])
    s.play(FadeIn(left_q[1], shift=DOWN * 0.3), FadeIn(right_q[1], shift=DOWN * 0.3),
           ReplacementTransform(r_left, r_left2), ReplacementTransform(r_right, r_right2), run_time=0.8)
    s.wait(0.8)

    # ---- the restart
    veil = Rectangle(width=15, height=9, stroke_width=0, fill_color=BG, fill_opacity=0.82)
    restart = chip("the app restarts", YELLOW, size=34, fill_opacity=0.3).scale(1.1)
    say(s, "Now restart the app…", FadeIn(veil), FadeIn(restart, scale=1.4), hold=0.2, run_time=0.6)
    s.play(Flash(restart, color=YELLOW, line_length=0.35, flash_radius=1.6, num_lines=14), run_time=0.9)
    s.play(FadeOut(left_q[0], shift=DOWN * 0.3), FadeOut(left_q[1], shift=DOWN * 0.3), FadeOut(r_left2),
           FadeOut(r_right2), FadeOut(veil), FadeOut(restart), run_time=0.9)
    s.wait(0.4)

    # ---- the third question
    r_left3 = result("the model sees 1 question", RED, result_slots[0])
    r_right3 = result("the model sees 3 questions", GREEN, result_slots[1])
    left_q[2].move_to(RIGHT * -3.6 + UP * -0.02)
    mark_left = cross_icon().next_to(r_left3, RIGHT, buff=0.25)
    mark_right = check_icon().next_to(r_right3, RIGHT, buff=0.25)
    say(
        s, "A third question arrives. RAM forgot everything. The database did not.",
        FadeIn(left_q[2], shift=DOWN * 0.3), FadeIn(right_q[2], shift=DOWN * 0.3),
        FadeIn(r_left3), FadeIn(r_right3), hold=0.3,
    )
    s.play(Create(mark_left), Create(mark_right), glow(containers[1], GREEN), run_time=0.9)
    s.wait(1.4)
    say(s, "In production, use a database checkpointer,|and one thread_id per conversation.",
        hold=3.0)


# ============================================================================ 6. grounding
def ch_grounding(s):
    header = chapter_header(6, "Is it grounded?")
    s.play(FadeIn(header), run_time=0.6)
    ask = VGroup(
        T("The prompt says: “use only the document”.", 38, FG),
        T("Does that guarantee a grounded answer?", 38, YELLOW, bold=True),
    ).arrange(DOWN, buff=0.35)
    s.play(FadeIn(ask, shift=UP * 0.3), run_time=0.8)
    s.wait(2.4)
    verdict = T("No. A prompt is a request, not a guarantee.", 38, RED, bold=True).move_to(ask[1])
    s.play(FadeOut(ask[1], shift=UP * 0.15), FadeIn(verdict, shift=UP * 0.15), run_time=0.8)
    s.wait(1.6)
    s.play(FadeOut(ask[0]), FadeOut(verdict), run_time=0.5)

    left = RoundedRectangle(width=6.5, height=3.9, corner_radius=0.2, stroke_color=BLUE, stroke_width=3,
                            fill_color=PANEL, fill_opacity=1).move_to(LEFT * 3.55 + UP * 0.55)
    right = RoundedRectangle(width=6.5, height=3.9, corner_radius=0.2, stroke_color=ORANGE, stroke_width=3,
                             fill_color=PANEL, fill_opacity=1).move_to(RIGHT * 3.55 + UP * 0.55)
    left_title = T("A draft answer, split into claims", 26, BLUE, bold=True).move_to(left.get_top() + DOWN * 0.4)
    right_title = T("What the agent retrieved", 26, ORANGE, bold=True).move_to(right.get_top() + DOWN * 0.4)
    row_y = [1.25, 0.3, -0.65]
    claims = [
        "6 paid sick days per year",
        "Note needed after 3 days in a row",
        "Sick days carry over, no limit",
    ]
    claim_mobs = [fit(T(c, 22, FG), 4.6).move_to(LEFT * 3.7 + UP * y) for c, y in zip(claims, row_y)]
    for mob in claim_mobs:
        mob.align_to(left, LEFT).shift(RIGHT * 0.45)
    evidence = [
        ["Employees receive 6 paid", "sick days per year."],
        ["A doctor's note is required after", "3 days in a row."],
        ["Unused vacation days carry over,", "up to 10. Sick leave is separate."],
    ]
    evidence_mobs = []
    for lines, y in zip(evidence, row_y):
        block = stack(*[T(t, 20, FG) for t in lines], gap=0.05).move_to(RIGHT * 3.5 + UP * y)
        block.align_to(right, LEFT).shift(RIGHT * 0.45)
        evidence_mobs.append(block)

    s.play(FadeIn(left), FadeIn(right), FadeIn(left_title), FadeIn(right_title), run_time=0.8)
    say(s, "Take an example answer. Check it claim by claim,|against the passages it was given.",
        LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in claim_mobs], lag_ratio=0.2),
        LaggedStart(*[FadeIn(m, shift=LEFT * 0.2) for m in evidence_mobs], lag_ratio=0.2), run_time=1.4, hold=0.8)

    marks = []
    for i in range(3):
        supported = i < 2
        color = GREEN if supported else RED
        hit = SurroundingRectangle(evidence_mobs[i], color=color, buff=0.12, corner_radius=0.08)
        hit.set_fill(color, 0.12)
        mark = (check_icon if supported else cross_icon)().move_to(LEFT * 0.85 + UP * row_y[i])
        marks.append(mark)
        s.play(Indicate(claim_mobs[i], color=YELLOW, scale_factor=1.06), run_time=0.6)
        s.play(Create(hit), Create(mark), run_time=0.6)
        if not supported:
            note = T("no passage supports this claim", 22, RED, bold=True)
            note.move_to(claim_mobs[i], aligned_edge=LEFT).shift(DOWN * 0.45)
            s.play(FadeIn(note, shift=UP * 0.1), run_time=0.5)
        s.wait(0.4)

    tracker = ValueTracker(0)
    bar_outline = Rectangle(width=6.0, height=0.32, stroke_color=MUTED, stroke_width=2).move_to(LEFT * 0.6 + DOWN * 2.35)
    fill = always_redraw(lambda: Rectangle(
        width=max(0.001, 6.0 * tracker.get_value()), height=0.32, stroke_width=0, fill_color=YELLOW, fill_opacity=0.95,
    ).align_to(bar_outline, LEFT).align_to(bar_outline, UP))
    value = always_redraw(lambda: T(f"{tracker.get_value():.2f}", 30, YELLOW, bold=True)
                          .next_to(bar_outline, RIGHT, buff=0.35))
    formula = T("faithfulness = supported claims ÷ all claims = 2 ÷ 3", 24, FG).move_to(DOWN * 1.8)
    say(s, "Two of the three claims are supported,|so the answer is not fully grounded.",
        FadeIn(formula), FadeIn(bar_outline), run_time=0.8, hold=0.1)
    s.add(fill, value)
    s.play(tracker.animate.set_value(2 / 3), run_time=1.6, rate_func=smooth)
    s.wait(1.6)

    # ---- ways to make answers trustworthy
    clear_caption(s)
    s.remove(fill, value)
    fade_all(s)
    s.add(chapter_header(6, "Is it grounded?"))
    title = T("Ways to make answers trustworthy", 32, FG, bold=True).move_to(UP * 2.0)
    steps = [("Prompt", "rules", TEAL), ("Force the", "search", MUTED), ("Cite and", "quote", MUTED),
             ("Verify", "claims", MUTED), ("Measure", "with evals", GREEN)]
    cards = VGroup(*[card(a, w=2.15, h=1.1, color=c, size=24, sub=b) for a, b, c in steps]).arrange(RIGHT, buff=0.42)
    cards.move_to(UP * 0.3)
    links = VGroup(*[arr(cards[i].get_right(), cards[i + 1].get_left(), MUTED, buff=0.04) for i in range(4)])
    tags = [chip("in this repo", TEAL), chip("ideas in the guide", MUTED), chip("ideas in the guide", MUTED),
            chip("ideas in the guide", MUTED), chip("next chapter", GREEN)]
    for c, t in zip(cards, tags):
        t.next_to(c, DOWN, buff=0.3)
    s.play(FadeIn(title), run_time=0.5)
    say(s, "This repo has the first layer. The rest needs a way to measure it.",
        LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.15),
        LaggedStart(*[GrowArrow(a) for a in links], lag_ratio=0.15),
        LaggedStart(*[FadeIn(t) for t in tags], lag_ratio=0.15), run_time=1.5, hold=1.0)
    s.play(glow(cards[4], GREEN, run_time=0.9))
    s.wait(1.6)


# ============================================================================ 7. evals
def ch_evals(s):
    header = chapter_header(7, "Evals")
    spec = [("Cases", TEAL), ("Runner", PURPLE), ("Agent", BLUE), ("Trace", TEAL), ("Evaluators", GREEN), ("Report", FG)]
    xs = [-5.375, -3.225, -1.075, 1.075, 3.225, 5.375]
    nodes = VGroup(*[card(t, w=1.8, h=0.85, color=c, size=22).move_to(RIGHT * x + UP * 1.55)
                     for (t, c), x in zip(spec, xs)])
    links = VGroup(*[arr(nodes[i].get_right(), nodes[i + 1].get_left(), MUTED, buff=0.04) for i in range(5)])
    key = CurvedArrow(nodes[0].get_bottom(), nodes[4].get_bottom(), angle=TAU / 8, color=YELLOW, stroke_width=4)
    key_label = T("the answer key goes to the graders only", 24, YELLOW, bold=True).move_to(DOWN * 0.75)

    s.play(FadeIn(header), run_time=0.5)
    say(s, "An eval runs repeatable cases, records what the agent did,|and scores the record.",
        LaggedStart(*[FadeIn(n, shift=DOWN * 0.2) for n in nodes], lag_ratio=0.12),
        LaggedStart(*[GrowArrow(a) for a in links], lag_ratio=0.12), run_time=1.6, hold=0.6)
    pulse = Dot(color=YELLOW, radius=0.12).move_to(nodes[0].get_left()).set_z_index(-1)
    s.add(pulse)
    for node in nodes:
        s.play(pulse.animate.move_to(node.get_center()), glow(node, YELLOW, run_time=0.5), run_time=0.5)
    s.play(FadeOut(pulse), run_time=0.2)
    say(s, "The answer key is never shown to the agent being tested.", Create(key), FadeIn(key_label), hold=2.4)

    clear_caption(s)
    fade_all(s)

    # ---- one average hides a regression
    s.add(chapter_header(7, "Evals"))
    base_y, unit = -1.45, 2.7
    groups = [
        ("Overall", ["17/20", "17/20"], [0.85, 0.85]),
        ("Answerable", ["11/14", "13/14"], [11 / 14, 13 / 14]),
        ("Unanswerable", ["6/6", "4/6"], [1.0, 4 / 6]),
    ]
    gx = [-5.0, -1.3, 2.4]
    colors = [BLUE, ORANGE]
    axis = Line(LEFT * 6.3 + UP * base_y, RIGHT * 6.3 + UP * base_y, color=BORDER, stroke_width=3)
    bar_groups, bar_mobs, value_mobs = [], [], []
    for (name, texts, heights), cx in zip(groups, gx):
        bars, vals = VGroup(), VGroup()
        for k, (txt, h) in enumerate(zip(texts, heights)):
            bar = Rectangle(width=0.8, height=h * unit, stroke_width=0, fill_color=colors[k], fill_opacity=0.9)
            bar.move_to(RIGHT * (cx + (k - 0.5) * 1.0) + UP * (base_y + h * unit / 2))
            bars.add(bar)
            vals.add(T(txt, 24, FG, bold=True).next_to(bar, UP, buff=0.12))
        label = T(name, 24, MUTED).move_to(RIGHT * cx + UP * (base_y - 0.4))
        bar_groups.append(VGroup(bars, vals, label))
        bar_mobs.append(bars)
        value_mobs.append(vals)
    legend = VGroup(
        VGroup(Square(0.26, stroke_width=0, fill_color=BLUE, fill_opacity=1), T("Candidate A", 22, FG)).arrange(RIGHT, buff=0.15),
        VGroup(Square(0.26, stroke_width=0, fill_color=ORANGE, fill_opacity=1), T("Candidate B", 22, FG)).arrange(RIGHT, buff=0.15),
    ).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to(LEFT * 5.4 + UP * 2.15)
    headline = T("Two candidates. Same overall score.", 32, FG, bold=True).move_to(UP * 2.55 + RIGHT * 0.8)

    s.play(FadeIn(axis), FadeIn(headline), FadeIn(legend), run_time=0.6)
    say(s, "Two example candidates both pass 17 of 20 cases: 85%. Are they equally good?",
        FadeIn(bar_groups[0], shift=UP * 0.2), hold=2.2)
    say(s, "Break the score down by category…",
        FadeIn(bar_groups[1], shift=UP * 0.2), FadeIn(bar_groups[2], shift=UP * 0.2), hold=1.0)
    bad = SurroundingRectangle(VGroup(bar_mobs[2][1], value_mobs[2][1]), color=RED, buff=0.12, corner_radius=0.08)
    bad_note = VGroup(T("invents answers", 24, RED, bold=True), T("on 2 of 6", 24, RED, bold=True))
    bad_note.arrange(DOWN, buff=0.06, aligned_edge=LEFT).next_to(bad, RIGHT, buff=0.3)
    say(s, "…and B invents answers for 2 of the 6 unanswerable questions.",
        Create(bad), FadeIn(bad_note, shift=LEFT * 0.1), hold=1.2)
    say(s, "Report by category, and set a gate on critical failures.", hold=2.6)

    clear_caption(s)
    fade_all(s)

    # ---- diagnose
    s.add(chapter_header(7, "Evals"))
    failed = card("Failed case", w=2.3, h=0.95, color=RED, size=24).move_to(LEFT * 5.3 + UP * 0.3)
    diamond = Polygon(LEFT * 1.55, UP * 1.0, RIGHT * 1.55, DOWN * 1.0, stroke_color=YELLOW, stroke_width=3,
                      fill_color=PANEL, fill_opacity=1).move_to(LEFT * 2.0 + UP * 0.3)
    question = VGroup(T("Was the evidence", 22, FG), T("retrieved?", 22, FG)).arrange(DOWN, buff=0.04).move_to(diamond)
    fix_retrieval = card("Fix retrieval", w=3.2, h=1.1, color=ORANGE, size=24, sub="chunking · top-k · embeddings")
    fix_retrieval.move_to(RIGHT * 2.0 + UP * 1.55)
    fix_generation = card("Fix generation", w=3.2, h=1.1, color=BLUE, size=24, sub="prompt · model")
    fix_generation.move_to(RIGHT * 2.0 + DOWN * 0.95)
    rerun = card("Rerun the", w=2.3, h=1.1, color=GREEN, size=24, sub="same cases").move_to(RIGHT * 5.5 + UP * 0.3)
    flows = VGroup(
        arr(failed.get_right(), diamond.get_left(), MUTED),
        arr(diamond.get_top() + UP * 0.0, fix_retrieval.get_left(), MUTED),
        arr(diamond.get_bottom(), fix_generation.get_left(), MUTED),
        arr(fix_retrieval.get_right(), rerun.get_top() + LEFT * 0.3, MUTED),
        arr(fix_generation.get_right(), rerun.get_bottom() + LEFT * 0.3, MUTED),
    )
    no_label = T("no", 24, ORANGE, bold=True).move_to(LEFT * 1.15 + UP * 1.85)
    yes_label = T("yes", 24, BLUE, bold=True).move_to(LEFT * 1.15 + DOWN * 1.35)
    s.play(FadeIn(failed), run_time=0.5)
    say(s, "When a case fails, trace it first:|did the agent even retrieve the evidence?",
        FadeIn(diamond), FadeIn(question), Create(flows[0]), run_time=1.0, hold=0.8)
    s.play(Create(flows[1]), FadeIn(fix_retrieval), FadeIn(no_label), run_time=0.8)
    s.play(Create(flows[2]), FadeIn(fix_generation), FadeIn(yes_label), run_time=0.8)
    say(s, "Change one thing, then rerun the same cases and compare.",
        Create(flows[3]), Create(flows[4]), FadeIn(rerun), hold=3.0)


# ============================================================================ 8. recap
def ch_recap(s):
    header = chapter_header(8, "Recap and next steps")
    left_title = T("In this repo", 32, GREEN, bold=True).move_to(LEFT * 3.5 + UP * 2.35)
    right_title = T("Next (designed, not built yet)", 32, YELLOW, bold=True).move_to(RIGHT * 3.5 + UP * 2.35)
    done = [
        ("3 visual study guides", "HTML explainers with diagrams"),
        ("A RAG agent on Azure OpenAI", "doc_qa_agent: one Python file"),
        ("Offline labs, no API key", "memory · grounding check · LangGraph"),
        ("An evals playbook", "metrics · judges · 64 interview Q&As"),
    ]
    todo = [
        ("Phase 1", "5 smoke cases + a baseline report"),
        ("Phase 2", "20-30 cases + a calibrated judge"),
        ("Phase 3", "CI gates + sampled production evals"),
    ]

    def row(title, sub, icon, color, dashed=False):
        text = VGroup(T(title, 24, FG, bold=True), T(sub, 20, MUTED)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        body = VGroup(icon, text).arrange(RIGHT, buff=0.3)
        frame = RoundedRectangle(width=6.5, height=0.9, corner_radius=0.14, stroke_color=color, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=1)
        fit(body, frame.width - 0.6)
        body.move_to(frame.get_center()).align_to(frame, LEFT).shift(RIGHT * 0.3)
        if dashed:
            frame = DashedVMobject(frame, num_dashes=60)
        return VGroup(frame, body)

    done_rows = VGroup(*[row(t, u, check_icon(GREEN, 0.28), GREEN) for t, u in done]).arrange(DOWN, buff=0.2)
    done_rows.move_to(LEFT * 3.5 + DOWN * 0.3)
    todo_rows = VGroup(*[row(t, u, Dot(radius=0.1, color=YELLOW), YELLOW, dashed=True) for t, u in todo])
    todo_rows.arrange(DOWN, buff=0.2).move_to(RIGHT * 3.5 + UP * 0.25)

    s.play(FadeIn(header), FadeIn(left_title), FadeIn(right_title), run_time=0.7)
    say(s, "What exists today: guides, a working RAG agent,|offline labs and an evals playbook.",
        LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in done_rows], lag_ratio=0.25), run_time=1.6, hold=1.4)
    say(s, "What is next: an eval runner, built in three small phases.",
        LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in todo_rows], lag_ratio=0.25), run_time=1.4, hold=2.4)

    clear_caption(s)
    fade_all(s)

    title = T("Start here", 56, FG, bold=True).move_to(UP * 2.45)
    steps = [("1", "Read the README"), ("2", "Open the explainers"), ("3", "Run the offline labs"), ("4", "Run the agent")]
    items = []
    for number, label in steps:
        badge = VGroup(Circle(radius=0.26, fill_color=YELLOW, fill_opacity=1, stroke_width=0),
                       T(number, 24, BG, bold=True))
        badge[1].move_to(badge[0])
        items.append(VGroup(badge, T(label, 26, FG, bold=True)).arrange(RIGHT, buff=0.25))
    chip_width = max(item.width for item in items) + 0.8
    chips = VGroup()
    for item in items:
        frame = RoundedRectangle(width=chip_width, height=0.8, corner_radius=0.16, stroke_color=BLUE,
                                 stroke_width=3, fill_color=PANEL, fill_opacity=1)
        item.move_to(frame).align_to(frame, LEFT).shift(RIGHT * 0.4)
        chips.add(VGroup(frame, item))
    chips.arrange(DOWN, buff=0.18).move_to(DOWN * 0.12)
    url = T("github.com/AshwinKAshok/agent-rag-evals-playground", 28, TEAL, mono=True).move_to(DOWN * 2.5)
    s.play(FadeIn(title, shift=UP * 0.2), run_time=0.6)
    s.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.25) for c in chips], lag_ratio=0.25), run_time=1.6)
    s.play(FadeIn(url, shift=UP * 0.15), run_time=0.7)
    s.wait(3.0)


# ============================================================================ scenes
CHAPTERS = [
    ("Title", ch_title),
    ("1 Why this project", ch_problem),
    ("2 LangChain vs LangGraph", ch_stack),
    ("3 Preparing the document", ch_ingest),
    ("4 Asking a question", ch_ask),
    ("5 Memory", ch_memory),
    ("6 Is it grounded", ch_grounding),
    ("7 Evals", ch_evals),
    ("8 Recap", ch_recap),
]


class FullVideo(Scene):
    def construct(self):
        for name, chapter in CHAPTERS:
            self.next_section(name)
            chapter(self)
            fade_all(self)


class Ch0Title(Scene):
    def construct(self):
        ch_title(self)


class Ch1Problem(Scene):
    def construct(self):
        ch_problem(self)


class Ch2Stack(Scene):
    def construct(self):
        ch_stack(self)


class Ch3Ingest(Scene):
    def construct(self):
        ch_ingest(self)


class Ch4Ask(Scene):
    def construct(self):
        ch_ask(self)


class Ch5Memory(Scene):
    def construct(self):
        ch_memory(self)


class Ch6Grounding(Scene):
    def construct(self):
        ch_grounding(self)


class Ch7Evals(Scene):
    def construct(self):
        ch_evals(self)


class Ch8Recap(Scene):
    def construct(self):
        ch_recap(self)
