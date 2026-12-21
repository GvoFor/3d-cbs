size(8cm, 0);
defaultpen(fontsize(8pt));
import three;

currentprojection = orthographic((3, 6, 1));
currentprojection = perspective((4, 5, 1));


real axis_size = 0.5;

void draw_axis(triple P1, triple P2, triple P3, string index) {
  triple P12 = P2 - P1;
  triple P23 = P3 - P2;
  real l12 = length(P12);
  real l23 = length(P23);
  triple t = P12 / l12;
  triple t2 = P23 / l23;
  triple b = cross(t, t2);
  b = b / length(b);
  triple n = cross(b, t);
  
  triple axis_origin = shift(n * axis_size * 0.2) * (P1 + P12/2);
  path3 t_axis = scale3(axis_size) * (O -- t);
  path3 n_axis = scale3(axis_size) * (O -- n);
  path3 b_axis = scale3(axis_size) * (O -- b);
  
  // real theta = atan2(P12.y, P12.x) * 180 / pi;
  
  draw(
    shift(axis_origin) * t_axis,
    arrow=Arrow3(size=3),
    L=Label("$\vec{t}_{" + index + "}$", position=EndPoint, fontsize(6pt), align=-X-Z)
  );
  
  draw(
    shift(axis_origin) * n_axis,
    arrow=Arrow3(size=3),
    L=Label("$\vec{n}_{" + index + "}$", position=EndPoint, fontsize(6pt))
  );
  
  draw(
    shift(axis_origin) * b_axis,
    arrow=Arrow3(size=3),
    L=Label("$\vec{b}_{" + index + "}$", position=EndPoint, fontsize(6pt))
  );
  
  /*
  draw(
    shift(axis_origin) * n_axis,
    arrow=Arrow(SimpleHead, size=3),
    L=rotate(theta) * Label("$\vec{n}_{" + index + "}$", position=EndPoint, align=rotate(theta) * E, fontsize(6pt))
  );
  */
}

/*
void draw_misalignment_angle(triple P1, triple P2, triple P3, string index, bool dir=CCW, align align=NoAlign) {
  pair t1 = (P2 - P1) / length(P2 - P1);
  pair t2 = (P3 - P2) / length(P3 - P2);
  
  draw(P2 -- P2 + axis_size * t1, dashed);
  draw(
    arc(P2, P2 + axis_size * 0.75 * t1, P2 + axis_size * 0.75 * t2, direction=dir),
    arrow=Arrow(TeXHead, size=1),
    L=Label("$\psi_{" + index + "}$", position=MidPoint, align=align, fontsize(6pt))
  );
}
*/

void draw_segment(triple P1, triple P2, real t0 = 0, real t1 = 1) {
  path3 p = P1 -- P2;
  p = subpath(p, t0, t1);
  draw(p);
}

void draw_dot_with_projections(triple P, string index, align align=NoAlign) {
  dot(P, linewidth(2pt));
  
  draw(P -- (P.x, P.y, 0), dotted);
  draw((P.x, P.y, 0) -- (0, P.y, 0), dotted);
  draw((P.x, P.y, 0) -- (P.x, 0, 0), dotted);
  
  label("$P_{" + index + "}$", P, align);
}


triple P1 = (-1, -2, 2);
triple P2 = (1, -1, 1);
triple P3 = (2.5, 1, 0.5);
triple P4 = (2, 2.5, -0.5);
triple P5 = (1, 4, 0);

draw_segment(P1, P2, t0=0.75);
draw_segment(P2, P3);
draw_segment(P3, P4);
draw_segment(P4, P5, t1=0.2);

draw_dot_with_projections(P2, 'm-1', align=X);
draw_dot_with_projections(P3, 'm', align=X);
draw_dot_with_projections(P4, 'm+1', align=X+Y);


draw_axis(P2, P3, P4, "m-1");
draw_axis(P3, P4, P5, "m");

axis_size = 3;
draw(
  (O -- axis_size * Y), arrow=Arrow3(size=3),
  L=Label("$\vec{i}$", position=EndPoint, align=N, fontsize(6pt))
);
draw(-axis_size / 6 * Y -- O, dashed);

draw(
  (O -- axis_size * Z), arrow=Arrow3(size=3),
  L=Label("$\vec{j}$", position=EndPoint, align=N, fontsize(6pt))
);
draw(-axis_size / 6 * Z -- O, dashed);

draw(
  (O -- axis_size * X), arrow=Arrow3(size=3),
  L=Label("$\vec{k}$", position=EndPoint, align=N, fontsize(6pt))
);
draw(-axis_size / 6 * X -- O, dashed);
