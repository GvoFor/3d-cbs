size(8cm, 0);
defaultpen(fontsize(8pt));
real linewidth = linewidth(currentpen);

import graph;

pair t = (1,0);
pair n = (0,1);
pair P1 = (0,0);
pair P2 = (1,0);
pair P12 = P2 - P1;
real l1 = length(P12);
real T0 = pi/4;
real T1 = -pi/3;
real M0 = -2*(2*T0 + T1) / l1;
real Q0 = 6*(T0 + T1) / l1^2;

real Wl(real l) {
  return T0 * l + M0 * l^2 / 2 + Q0 * l^3 / 6;
}


real Tl(real l) {
  return T0 + M0 * l + Q0 * l^2 / 2;
}

pair Pl(real l) {
  return P1 + l * t; 
}

pair P(real l) {
  real theta = Tl(l);
  real w = Wl(l);
  pair n_corrected = -sin(theta) * t + cos(theta) * n;
  //n_corrected = n;
  return Pl(l) + w * n_corrected;
}

path g = graph(P, 0, l1);
path pl = P1--P2;


draw(g);
draw(pl, dashed);
dot(P1, linewidth(2pt));
dot(P2, linewidth(2pt));
label(pl, L=Label("$P_{m-1}$", position=BeginPoint));
label(pl, L=Label("$P_{m}$", position=EndPoint));

pair axis_origin = shift(0, 0.02*l1) * (P1 + P12 * 0.4);
path t_axis = scale(0.1 * l1) * ((0,0) -- t);
path n_axis = scale(0.1 * l1) * ((0,0) -- n);
draw(
  shift(axis_origin) * t_axis,
  arrow=Arrow(SimpleHead, size=3),
  L=Label("$\vec{t}_m$", position=EndPoint, align=N, fontsize(6pt))
);
draw(
  shift(axis_origin) * n_axis,
  arrow=Arrow(SimpleHead, size=3),
  L=Label("$\vec{n}_m$", position=EndPoint, align=E, fontsize(6pt))
);

draw(
  shift(0,-0.05*l1) * (P1 -- P2),
  arrow=Arrows(SimpleHead, size=4),
  L=Label("$l_m$", position=MidPoint, align=(0,0), filltype=Fill(white))
);


real l_x = l1 * 0.25;
pair Pl_x = Pl(l_x);
pair P_x = P(l_x);
real h = (P_x.y - Pl_x.y) * 1.75;

dot(Pl_x, linewidth(2pt));
label("$l_1$", Pl_x, 1.5S, fontsize(6pt));

dot(P_x, linewidth(2pt));
label("$\vec{R}_m(l_1)$", P_x, 2N+0.5W, fontsize(6pt));

draw(
  Pl_x -- P_x,
  arrow=Arrow(SimpleHead, size=4),
  margin=TrueMargin(0, 2.5 * linewidth),
  L=Label("$W(l_1)$", position=MidPoint, align=W, fontsize(6pt))
);


pair theta_arrow_begin = shift(0, (P_x.y - Pl_x.y) * 0.75) * Pl_x;
draw(Pl_x -- shift(0, h) * Pl_x, dashed + gray);
draw(
  arc(Pl_x, theta_arrow_begin, P_x),
  arrow=Arrow(TeXHead, size=1),
  L=Label("$\theta(l_1)$", position=MidPoint, align=N + 0.5 E, filltype=Fill(white), fontsize(6pt))
);




l_x =  l1 * 0.7;
Pl_x = Pl(l_x);
P_x = P(l_x);

dot(Pl_x, linewidth(2pt));
label("$l_2$", Pl_x, 1.5S, fontsize(6pt));

dot(P_x, linewidth(2pt));
label("$\vec{R}_m(l_2)$", P_x, NE, fontsize(6pt));

draw(
  Pl_x -- P_x,
  arrow=Arrow(SimpleHead, size=4),
  margin=TrueMargin(0, 2.5 * linewidth),
  L=Label("$W(l_2)$", position=MidPoint, align=E, fontsize(6pt))
);


pair theta_arrow_begin = shift(0, (P_x.y - Pl_x.y) * 0.75) * Pl_x;
draw(Pl_x -- shift(0, h) * Pl_x, dashed + gray);
draw(
  arc(Pl_x, theta_arrow_begin, P_x, CW),
  arrow=Arrow(TeXHead, size=1),
  L=Label("$\theta(l_2)$", position=MidPoint, align=N + 0.4 W, filltype=Fill(white), fontsize(6pt))
);



//real dl = 0.0001;
//pair dP = P(dl) - P(0);
//label((string) (180 * atan2(dP.y, dP.x) / pi), P1, N + 2*E);