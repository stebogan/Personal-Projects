# Feynman Loci

A personal notebook for the Feynman technique and memory palaces. It's one HTML page, built to run as a claude.ai Artifact so it works in the Claude app on iPhone.

**Live app:** https://claude.ai/artifact/GGiGRgjS4oS6Ky9jCChNQF (private to the owner)

## What it does

**Feynman sessions.** Each session goes through five steps:

0. **Frame**: what you're working on, why, the key terms you tend to lean on, a brain-dump of what you already know, and a 1–5 confidence rating.
1. **Explain**: write it for a 12-year-old, a smart friend, or a new teammate. A clarity meter shows the reading grade level (Flesch–Kincaid), sentence length, jargon (long words, acronyms and your own key terms) and hand-wave words ("basically", "somehow"…), all highlighted inline as you type.
2. **Gaps**: the *Notebook of things I don't know about*. You get suggested gaps based on the jargon and hand-waving it found, and Claude can play the curious listener and ask the questions your explanation can't answer yet.
3. **Refine**: answer each gap with a source, rewrite the explanation (compared against draft 1), add an analogy (Claude can suggest some, along with where each one breaks down), and write a one-liner of 20 words or fewer.
4. **Lock in**: rate your confidence again, write review cards (or have Claude draft them), and send them to a memory palace.

There are six session types, each with its own prompts: learn a concept, solve a problem (rubber-ducking), think through a decision, learn a skill, digest a book or paper, and prepare to teach.

**Memory palaces.** You can build a route through a place you know (15 ready-made home stations, an empty route, or stations Claude suggests for a place you describe). There's a route map, reorderable stations, a "fill from a list" paste box, Claude-generated vivid image ideas for each station, and a **walk mode** that quizzes you station by station (forwards or backwards).

**Review.** Cards and palace walks are scheduled with an SM-2 spaced-repetition algorithm. The Review tab shows everything that's due today.

**Storage.** Inside claude.ai, data is saved privately to your Claude account (the artifact's per-user store) and syncs across devices. Opened anywhere else, it falls back to the browser's localStorage. Export and import JSON backups from the Today tab.

## Using it on iPhone

1. Open the live app link in the Claude iOS app (or in Safari while signed in to claude.ai).
2. Pin it in claude.ai so it's one tap away.
3. To explain out loud, use the keyboard's microphone key. The in-page "Speak" button only appears where dictation is supported (desktop browsers and the desktop app).

The Claude-powered features (curious-student critique, card drafting, analogies, image ideas, station suggestions) run on your own Claude account and ask for permission the first time you use them. Everything else works without them.

## Editing

`index.html` is the whole app: plain HTML, CSS and vanilla JS, with no build step. It is written in the artifact page format (no `<html>`/`<head>` wrapper). Republish it to the same artifact URL after making changes.
