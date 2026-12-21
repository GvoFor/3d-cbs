size(8cm, 0);
defaultpen(fontsize(8pt));
//settings.render = 0;

import three;
import graph3;

triple t = Y;
triple n = Z;
triple b = X;

//currentprojection = perspective(-4t + b + n);

triple t_start = 4t + 5n + 3b;
t_start = t_start / length(t_start);
triple t_start_tn = t_start - dot(t_start, b) * b;
triple t_start_tb = t_start - dot(t_start, n) * n;

draw(
  (O -- t),
  arrow=Arrow3(size=3),
  L=Label("$\vec{t}_1$", position=EndPoint, align=2n-t)
);
draw(
  (O -- n),
  arrow=Arrow3(size=3),
  L=Label("$\vec{n}_1$", position=EndPoint)
);
draw(
  (O -- b),
  arrow=Arrow3(size=3),
  L=Label("$\vec{b}_1$", position=EndPoint, align=2n-b)
);


draw(
  (O -- t_start),
  arrow=Arrow3(size=3),
  L=Label("$\vec{t}_{start}$", position=EndPoint, align=n)
);

draw(
  (O -- t_start_tn),
  arrow=Arrow3(size=3),
  L=Label("$\vec{t}^{b}_{start}$", position=EndPoint),
  dashed
);
draw(
  (O -- t_start_tb),
  arrow=Arrow3(size=3),
  L=Label("$\vec{t}^{n}_{start}$", position=EndPoint),
  dashed
);

draw(
  (t_start -- t_start_tn), dotted
);

draw(
  (t_start -- t_start_tb), dotted
);

draw(
  arc(O, 0.5 * length(t_start_tn) * t, t_start_tn),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\theta^{b}_{start}$", position=MidPoint, align=t+n)
);

draw(
  arc(O, 0.5 * length(t_start_tb) * t, t_start_tb),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\theta^{n}_{start}$", position=MidPoint, align=3t+b)
);

