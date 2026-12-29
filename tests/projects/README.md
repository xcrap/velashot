# Sample projects

Fourteen project files from Bloodshot, copied unchanged from its `assets/pictures/`. The tests `projectdoc` and `projectdocvalid` load, check and write them, and compare the result with Python's own JSON reader and with revisions pinned from Bloodshot.

Bloodshot is under the MIT License, © 2026 Anomaly. The full text is in [LICENSE.bloodshot](../../LICENSE.bloodshot).

Three files name something that is not copied: `images.json` and `fast-motion.json` a picture, `chart.png`, and `text.json` a font, `../fonts/anton.ttf`. The tests check the documents and open neither.

`render-comp-motion.png`, `render-groups.png`, `render-paths.png` and `render-strokes.png` are the pictures that Bloodshot approved for the projects of the same name, at frame 12 for comp-motion and strokes and frame 0 for the others. The test `projectrenderscene` compares its frames with them.
