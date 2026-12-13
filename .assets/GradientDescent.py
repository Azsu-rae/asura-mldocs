from manim import *
from manim_slides import Slide

class GradientDescent(Slide):
    def construct(self):
        title = Text("Gradient descent")
        self.play(Write(title))
        self.next_slide()                      # pause: press → to continue

        self.play(title.animate.to_edge(UP))
        axes = Axes()
        curve = axes.plot(lambda x: 0.2 * x**2)
        self.play(Create(axes), Create(curve))
        self.next_slide(loop=True)             # this part loops until you advance

        dot = Dot(axes.c2p(-3, 1.8), color=RED)
        self.play(dot.animate.move_to(axes.c2p(0, 0)))
        self.next_slide()

        self.play(FadeOut(VGroup(axes, curve, dot, title)))
