# The video

A skate part that explains itself: slams, spots and an ender filmed on a fisheye, with two shots in the middle that show how it works. Not posted anywhere yet.

Every robot on screen is a recorded attempt, run by a saved policy and judged by `src/events.py`. The pictures use the website's own robot, yard and lens from `site/src`, and are drawn at exact times in a headless Chrome. It is silent. The owner did not like the synthesized sound and will want a song instead.

```bash
PYTHONPATH=. python video/record.py save             # In the scoring environment. Poses at 400 Hz, to video/data.
PYTHONPATH=. python video/record.py crowd 784 8000   # The crowd. About 45 processor minutes, so run it on Adroit.
node video/render.mjs still "blind@3.8" 1280 720     # One frame, to video/out.
node video/render.mjs film all 1920 1080 60 final    # The whole film, to video/out/final.mp4.
```

`shots.js` is the film, shot by shot. `record.py` lists the attempts it uses, and places the crowd so that nobody rolls through anybody.

**Before posting:** record the full crowd of 784, because the draft repeats 60 attempts. Clear the rights to the April board graphic. Check the "first humanoid tre flip" claim again if a caption uses it.
