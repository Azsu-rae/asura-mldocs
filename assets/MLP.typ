#set page(width: auto, height: auto, margin: 6pt, fill: none)
#set text(fill: rgb("#cdd6f4"))                      // keep light text if it will sit on a dark page

#import "@preview/cetz:0.5.3"
#cetz.canvas({
  import cetz.draw: *

  let names = ("Input Layer", "Hidden Layer", "Output Layer")
  let colors = (red, blue, green)
  let rgbcolors = (rgb("#ff0000"), rgb("#0000ff"), rgb("#00ff00"))
  let lightrgbcolors = (rgb("#ff9999"), rgb("#9999ff"), rgb("#99ff99"))
  let displayed_layers = (4, 3, 2) // displayed sizes
  let layers = (4, 3, 2)           // actual sizes
  let cap = 10                     // max slots drawn per layer
  let gap-x = 5
  let gap-y = 1.2

  let name(l) = names.at(l)
  let pos(l, k) = (l * gap-x, -(k - (displayed_layers.at(l) - 1) / 2) * gap-y)
  let color(l) = colors.at(l)
  let rgbcolor(l) = rgbcolors.at(l)
  let lightrgbcolor(l) = lightrgbcolors.at(l)

  // connections, skipping the dots slots
  for l in range(displayed_layers.len() - 1) {
    for i in range(displayed_layers.at(l)) {
      for j in range(displayed_layers.at(l + 1)) {
        line(pos(l, i), pos(l + 1, j), stroke: 0.4pt + rgb("#7c7076"))
      }
    }
  }

  // neurons and dots
  for l in range(displayed_layers.len()) {
    content(pos(l, -1), text(size: 16pt, fill: color(l), name(l)))
    for k in range(displayed_layers.at(l)) {
      circle(pos(l, k), radius: 0.35, fill: lightrgbcolor(l), stroke: 0.8pt + rgbcolor(l))
    }
  }
})
