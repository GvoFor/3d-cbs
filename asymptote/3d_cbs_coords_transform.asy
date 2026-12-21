size(8cm, 0);
defaultpen(fontsize(8pt));
import three;
settings.render=0;

currentprojection = perspective((6,6,2));


real axis_size = 1;
real angle_pctg = axis_size * 0.75;

triple[] get_and_draw_axis(triple P1, triple P2, triple P3, string index) {
  triple P12 = P2 - P1;
  triple P23 = P3 - P2;
  real l12 = length(P12);
  real l23 = length(P23);
  triple t = P12 / l12;
  triple t2 = P23 / l23;
  triple b = cross(t, t2);
  b = b / length(b);
  triple n = cross(b, t);
  
  triple axis_origin = P1;
  path3 t_axis = scale3(axis_size) * (O -- t);
  path3 n_axis = scale3(axis_size) * (O -- n);
  path3 b_axis = scale3(axis_size) * (O -- b);
  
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
  
  triple[] result = { t, n, b };
  return result;
}


void draw_segment(triple P1, triple P2, real t0 = 0, real t1 = 1, pen style=dotted) {
  path3 p = P1 -- P2;
  p = subpath(p, t0, t1);
  draw(p, style);
}

real angle(triple v1, triple v2, triple axis) {
  real sign = dot(cross(v1, v2), axis) > 0 ? 1 : -1;
  return acos(dot(v1, v2));
}


triple P1 = (0, 0, 0);
triple P2 = (0, 2, 0);
triple P3 = (0, 6, 2);
triple P4 = (2, 6, 4);

draw_segment(P1, P2);
draw_segment(P2, P3, t1=0.3);

dot(P1, linewidth(2pt));
dot(P2, linewidth(2pt));

triple[] axis1 = get_and_draw_axis(P1, P2, P3, "m-1");
triple t1 = axis1[0];triple n1 = axis1[1];triple b1 = axis1[2];
triple[] axis2 = get_and_draw_axis(P2, P3, P4, "m");
triple t2 = axis2[0];triple n2 = axis2[1];triple b2 = axis2[2];

real phi = angle(t1, t2, b1);


triple n1_rotated = rotate(degrees(phi), b1) * n1;
triple b1_rotated = b1;

draw(
  shift(P2) * (O -- t1), dashed, arrow=Arrow3(size=3),
  L=Label("$\vec{t}_{m-1}$", position=EndPoint, fontsize(6pt))
);

draw(
  shift(P2) * (O -- n1_rotated), dashed, arrow=Arrow3(size=3),
  L=Label("$\vec{n}_{m-1}^{\psi}$", position=EndPoint, fontsize(6pt))
);

draw(
  shift(P2) * (O -- b1_rotated), dashed, arrow=Arrow3(size=3),
  L=Label("$\vec{b}_{m-1}^{\psi}$", position=EndPoint, fontsize(6pt))
);

draw(
  shift(P2) * arc(O, angle_pctg * t1, angle_pctg * t2),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\psi_{m-1}$", position=MidPoint, fontsize(6pt))
);

draw(
  shift(P2) * arc(O, n1_rotated * 0.75, n2),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\omega_{m-1}$", position=MidPoint, fontsize(6pt))
);

draw(
  shift(P2) * arc(O, b1_rotated * 0.75, b2),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\omega_{m-1}$", position=MidPoint, fontsize(6pt))
);
