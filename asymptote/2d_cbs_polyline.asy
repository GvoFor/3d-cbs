size(8cm, 0);
defaultpen(fontsize(8pt));

real axis_size = 0.5;

void draw_axis(pair P1, pair P2, string index) {
  pair P12 = P2 - P1;
  real l1 = length(P12);
  pair t = P12 / l1;
  pair n = rotate(90) * t;
  
  pair axis_origin = shift(n * axis_size * 0.2) * (P1 + P12/2);
  path t_axis = scale(axis_size) * ((0,0) -- t);
  path n_axis = scale(axis_size) * ((0,0) -- n);
  
  real theta = atan2(P12.y, P12.x) * 180 / pi;
  
  draw(
    shift(axis_origin) * t_axis,
    arrow=Arrow(SimpleHead, size=3),
    L=rotate(theta) * Label("$\vec{t}_{" + index + "}$", position=EndPoint, align=rotate(theta) * N, fontsize(6pt))
  );
  draw(
    shift(axis_origin) * n_axis,
    arrow=Arrow(SimpleHead, size=3),
    L=rotate(theta) * Label("$\vec{n}_{" + index + "}$", position=EndPoint, align=rotate(theta) * E, fontsize(6pt))
  );
}


void draw_misalignment_angle(pair P1, pair P2, pair P3, string index, bool dir=CCW, align align=NoAlign) {
  pair t1 = (P2 - P1) / length(P2 - P1);
  pair t2 = (P3 - P2) / length(P3 - P2);
  
  draw(P2 -- P2 + axis_size * t1, dashed);
  draw(
    arc(P2, P2 + axis_size * 0.75 * t1, P2 + axis_size * 0.75 * t2, direction=dir),
    arrow=Arrow(TeXHead, size=1),
    L=Label("$\psi_{" + index + "}$", position=MidPoint, align=align, fontsize(6pt))
  );
}

void draw_segment(pair P1, pair P2, real t0 = 0, real t1 = 1) {
  path p = P1 -- P2;
  p = subpath(p, t0, t1);
  draw(p);
}

pair P1 = ( 1,  3);
pair P2 = ( 0,  0);
pair P3 = ( 2, -2);
pair P4 = ( 5, -1);
pair P5 = ( 8, -2);

draw_segment(P1, P2, t0=0.8);
draw_segment(P2, P3);
draw_segment(P3, P4);
draw_segment(P4, P5, t1=0.2);

dot(P2, linewidth(2pt));
dot(P3, linewidth(2pt));
dot(P4, linewidth(2pt));
label("$P_{m-2}$", P2, 0.5N + E);
label("$P_{m-1}$"  , P3, SW);
label("$P_{m}$", P4, NW);

draw_misalignment_angle(P1, P2, P3, "m-2");
draw_misalignment_angle(P2, P3, P4, "m-1");
draw_misalignment_angle(P3, P4, P5, "m", dir=CW, align=E);

draw_axis(P2, P3, "m-1");
draw_axis(P3, P4, "m");
pair axis_origin = P2 + 2.5E + 0.5S;
draw(
  shift(axis_origin) * ((0,0) -- axis_size * E),
  arrow=Arrow(SimpleHead, size=3),
  L=Label("$\vec{i}$", position=EndPoint, align=N, fontsize(6pt))
);
draw(
  shift(axis_origin) * ((0,0) -- axis_size * N),
  arrow=Arrow(SimpleHead, size=3),
  L=Label("$\vec{j}$", position=EndPoint, align=N, fontsize(6pt))
);


