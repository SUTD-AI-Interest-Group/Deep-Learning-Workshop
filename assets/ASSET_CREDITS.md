# Visual assets

Original illustrations generated with the built-in image generation tool for this workshop, inspired by the supplied Japanese travel-poster references. They are conceptual illustrations, not dataset samples.

## railway

Use case: illustration-story. Asset type: wide presentation background, 16:9. Create an original minimalist Japanese coastal railway travel-poster illustration. Calm pale powder blue sky with generous empty upper half, deep navy fine outlines, small cream-and-forest-green train crossing along the very bottom beside a tiny coastal station, blue sea, distant clouds, muted vermilion sun. Flat screen-print shapes, slight paper grain, off-white margins, sophisticated restrained palette. Quiet summer afternoon. Train and station occupy bottom third only. NO text, NO letters, NO logos, NO watermark. This will be the background of an educational slide with editable text over the sky.

## tensor

Use case: scientific-educational. Asset type: simple classroom illustration in a square image. Off-white paper #F5F0E5, deep navy outlines, dusty sky blue, muted red and sage green. Show one small stylized square cat photo at left separating into exactly three square pixel grids stacked in depth at right: red channel, green channel, blue channel, with thin simple arrows. Flat editorial Japanese textbook aesthetic, very clean lots of space. Label only 'R', 'G', 'B'. No other text, no equations, no decorative badges. Accurate concept: an RGB image consists of three equal-size two-dimensional channels.

## dense

Use case: scientific-educational. Asset type: square classroom diagram. Off-white paper #F5F0E5, deep navy thin lines, muted sky blue and sage and vermilion. A very simple fully connected neural network with 3 input nodes on left, 4 hidden nodes middle, 2 output nodes right. Every input connects to every hidden node and every hidden to every output. Neat spacious alignment, circles filled sky blue / sage / vermilion. No labels, no text, no decorative motifs. Precise, sparse, Japanese textbook print aesthetic.

## convolution

Use case: scientific-educational. Asset type: square classroom diagram. Off-white paper #F5F0E5, navy fine outlines, sage and muted vermilion. Show an input 5 by 5 square grid, a highlighted 3 by 3 window in upper left, one separate 3 by 3 filter with simple plus/minus symbols, and a smaller 3 by 3 output grid with top-left cell highlighted. Connect highlighted input region and filter to highlighted output with clear thin arrows. Extremely clean flat educational diagram, Japanese printed textbook aesthetic. Labels only 'image', 'filter', 'feature map'. No other text, no equations, no irrelevant decoration.

## Dataset plots

`cifar25.png` shows the first 25 original CIFAR-10 training images. `augmentation.png` shows ten transformed views of the first training image using the notebook pipeline. Both were plotted from the checksum-verified dataset. Dataset credit: Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## loss_probability.png · slide 24

Generated with the built-in image generation tool. This is a conceptual cat illustration, not a CIFAR-10 sample or measured prediction. The loss values and equations on the slide are editable objects.

Use case: scientific-educational. Asset type: landscape classroom illustration, 3:2 aspect ratio. Create a clean neo-pixel Japanese textbook illustration for a CIFAR-10 deep-learning workshop. Solid warm ivory background #F5F0E5, dark navy #183C4A outlines, sage green #7B9071, muted vermilion #C65A3A, powder blue #9FC9D8. Crisp deliberate pixel-art edges, very restrained palette, no gradients or shadows. At the left, one square pixel-art portrait of a recognizable orange-and-cream CAT. Above it label 'TRUE CLASS: CAT' in legible pixel lettering. From the same cat, two clean branching arrows point right to two spacious horizontal probability strips, one above the other. Top strip has exactly TEN equally sized square slots: NINE sage filled slots and ONE empty ivory slot. Label it 'p(cat) = 0.9'. Bottom strip has exactly TEN slots: ONE sage filled slot and NINE empty ivory slots. Label it 'p(cat) = 0.1'. The probability strips represent probability assigned to the TRUE CAT class, not classification accuracy. Top and bottom strips have identical widths. Leave generous margins and empty space between branches. No headings other than the specified labels. No loss numbers, no formula, no extra classes, no percent-accuracy text, no decorations, no logo, no watermark. The visual should be immediately understandable when scaled to 560 pixels wide on a projected slide.

## gradient_steps.png · slide 25

Generated with the built-in image generation tool. A schematic one-weight loss landscape, not measured training data. All arrows compare alternative updates from the same starting point.

Use case: scientific-educational. Asset type: landscape classroom illustration, 3:2 aspect ratio. Create a mathematically coherent but friendly neo-pixel Japanese textbook diagram for gradient descent and learning-rate intuition. Solid warm ivory background #F5F0E5, dark navy #183C4A, powder blue #9FC9D8, sage #7B9071 and muted vermilion #C65A3A. Crisp deliberate pixel edges. Show ONE large clean U-shaped loss curve on a 2D plot, with vertical axis labelled 'Loss' and horizontal axis labelled 'Weight'. The bottom of the bowl is centered. Mark ONE navy circular starting point high on the LEFT slope, labelled 'start'. From that same starting point draw THREE clearly distinct update paths to endpoints on the curve: a short powder-blue arrow to a point slightly down the same left slope labelled 'small step'; a medium sage-green arrow to a point near the bottom labelled 'useful step'; a long muted-vermilion dashed arrow that crosses the bottom and ends HIGH on the RIGHT slope, higher than the starting point, labelled 'too large'. Ensure every arrowhead points from the starting point toward its destination, in the increasing-weight direction. Three paths are schematic parameter jumps, not motion constrained to a physical track. Use clean uncluttered spacing and legible simple pixel labels. The increasing-weight direction here is the negative-gradient direction at the starting point; do not label it gradient. No numeric ticks, no equations, no train, no people, no decorations, no heading, no watermark. The image should make clear that too small moves slowly and too large can overshoot. It is a one-dimensional intuition diagram, not a measured training result.

### Correction prompts

Edit this educational diagram. Keep the entire existing composition, colors, labels, U-shaped navy loss curve, navy start marker, green useful-step marker, red too-large-step marker, axes, pixel style, and all text unchanged. Correct ONLY the small-step endpoint: the blue circular marker currently floats above/right of the navy curve. Move this blue circle LEFT so its center sits exactly ON the navy U-shaped curve at roughly the same vertical level, below the start point. Shorten the blue arrow so it points from the navy start point to this corrected blue circle on the curve. Move the small-step speech bubble pointer so it points precisely at the corrected blue circle. Every colored endpoint must lie on the same navy loss curve. Do not redraw the curve to pass through the old blue point. Do not move any other endpoint. Preserve crisp pixel edges.

Make exactly one correction to this diagram and preserve everything else. The sage-green 'useful step' arrow must start at the navy START dot, NOT at the blue small-step dot. Replace only the green diagonal arrow shaft with a complete straight sage-green arrow from the navy start circle near (327,404) directly to the green bottom circle near (782,864). At its upper part this green line goes through the blank space to the RIGHT of the light-blue arrow, so it must not touch the blue dot. Preserve the U curve, all four dots at their current positions, labels and blue and red arrows unchanged. The final diagram must show three alternative arrows sharing the same navy start point: blue to blue, green directly to green, red to red. It must NOT look like a sequence navy-to-blue-to-green.

## Slide background illustrations

Five original transparent illustrations generated with the built-in image generation tool for the restored ivory, navy, powder-blue, sage and vermilion theme:

- `background_station.png`: coastal station and local train.
- `background_camera.png`: camera, photographic prints and a potted plant.
- `background_town.png`: Japanese houses, shopfront and railway crossing.
- `background_journey.png`: local train on a coastal curve.
- `background_study.png`: retro computer, books, tea and bonsai.

These are decorative scenery, not dataset samples or model outputs. Full generation prompts are preserved in [background_prompts.json](background_prompts.json).

## Application font

The Streamlit app bundles [Press Start 2P](https://github.com/google/fonts/tree/main/ofl/pressstart2p) from Google Fonts. Its SIL Open Font License is included in [the app's font directory](../streamlit-app/assets/fonts/OFL.txt). The app reuses `background_camera.png` from the slide artwork.

## Club logo

`sutd-ai-logo.png` is the SUTD AI Interest Group logo supplied by the club. The original artwork, colours, proportions and transparency are preserved.
