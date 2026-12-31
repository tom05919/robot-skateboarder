# The video

A skate part that explains itself: slams, spots and an ender filmed on a fisheye, with two shots in the middle that show how it works. Not posted anywhere yet.

Every robot on screen is a recorded attempt, run by a saved policy and judged by `src/events.py`. The pictures use the website's own robot, yard and lens from `site/src`, and are drawn at exact times in a headless Chrome. It is silent. The owner did not like the synthesized sound and will want a song instead.

```bash
PYTHONPATH=. python video/record.py save             # In the scoring environment. Poses at 400 Hz, to video/data.
PYTHONPATH=. python video/record.py crowd 784 8000   # The crowd. About 45 processor minutes, so use Adroit: eight jobs of
                                                     # `part 98 FIRST`, copy video/data/part_*.npz back, then `join`.
node video/render.mjs still "blind@3.8" 1280 720     # One frame, to video/out.
node video/render.mjs film all 1920 1080 60 final    # The whole film, to video/out/final.mp4.
```

`shots.js` is the film, shot by shot. `record.py` lists the attempts it uses, and places the crowd so that nobody rolls through anybody.

**The finished cut** is `video/out/final.mp4`, 47.8 seconds, 1080p at 60 frames a second, drawn on 2026-12-30. Its crowd is 784 different tre flips down three stairs from starts 8000 to 8783, and 715 of them landed. That is 91%, a little under the 94 of 100 in the official test, which the last caption quotes.

The owner confirmed on 2026-12-30 that they have permission to show the April board graphic.

**Before posting:** check the "first humanoid tre flip" claim again if a caption uses it.
