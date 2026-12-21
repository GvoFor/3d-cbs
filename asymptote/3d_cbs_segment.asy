size(8cm, 0);
defaultpen(fontsize(8pt));
settings.render = 0;


import three;
import graph3;

//currentprojection = orthographic((0, 0.5, 5));

triple t = Y;
triple n = Z;
triple b = X;
triple P1 = O;
triple P2 = t;
triple P12 = P2 - P1;
real l1 = length(P12);
real Tn0 = -pi/4;
real Tb0 =  pi/4;
real Tn1 =  pi/4;
real Tb1 = -pi/4;
real Mn0 = 2*(2*Tn0 + Tn1) / l1;
real Mb0 = 2*(2*Tb0 + Tb1) / l1;
real Qn0 =  6*(Tb0 + Tb1) / l1^2;
real Qb0 = -6*(Tn0 + Tn1) / l1^2;

/*
Qn = Qn0
Qb = Qb0
Mn = Mn0 + s Qb0
Mb = Mb0 - s Qn0
Tn = Tn0 - s Mn0 - s^2/2 Qb0
Tb = Tb0 - s Mb0 + s^2/2 Qn0
Wn = s (  Tb0 - s/2 Mb0 + s^2/6 Qn0 )
Wb = s ( -Tn0 + s/2 Mn0 + s^2/6 Qb0 )


Qn0 = 6 (Tb0 + Tb1) / s1^2
Mb0 = 2 (2Tb0 + Tb1) / s1

Qb0 = -6 (Tn0 + Tn1) / s1^2
Mn0 = 2 (2Tn0 + Tn1) / s1
*/

real Wn(real l) {
  return Tb0 * l - Mb0 * l^2 / 2 + Qn0 * l^3 / 6;
}
real Wb(real l) {
  return -Tn0 * l + Mn0 * l^2 / 2 + Qb0 * l^3 / 6;
}


real Tn(real l) {
  return Tn0 - Mn0 * l - Qb0 * l^2 / 2;
}
real Tb(real l) {
  return Tb0 - Mb0 * l + Qn0 * l^2 / 2;
}

triple Pl(real l) {
  return P1 + l * t; 
}

triple Pn(real l) {
  real theta = Tb(l);
  real w = Wn(l);
  triple n_corrected = -sin(theta) * t + cos(theta) * n;
  return Pl(l) + w * n_corrected;
}
triple Pb(real l) {
  real theta = Tn(l);
  real w = Wn(l);
  triple b_corrected = +sin(theta) * t + cos(theta) * b;
  return Pl(l) + w * b_corrected;
}
triple P(real l) {
  real theta_n = Tn(l);
  real theta_b = Tb(l);
  real w_n = Wn(l);
  real w_b = Wb(l);
  triple n_corrected = -sin(theta_b) * t + cos(theta_b) * n;
  triple b_corrected = +sin(theta_n) * t + cos(theta_n) * b;
  return Pl(l) + w_n * n_corrected + w_b * b_corrected;
}

path3 g = graph(P, 0, l1);
path3 gn = graph(Pn, 0, l1);
path3 gb = graph(Pb, 0, l1);
path3 pl = P1--P2;


draw(g);
draw(gn, dotted);
draw(gb, dotted);
draw(pl, dashed);
dot(P1, linewidth(2pt));
dot(P2, linewidth(2pt));
label(pl, L=Label("$P_{m-1}$", position=BeginPoint), align=b+n-t);
label(pl, L=Label("$P_{m}$", position=EndPoint));


// triple axis_origin = shift(0.02*l1*n) * (P1 + 2*P12/3);
triple axis_origin = P1;
path3 t_axis = scale3(0.2 * l1) * (O -- t);
path3 n_axis = scale3(0.2 * l1) * (O -- n);
path3 b_axis = scale3(0.2 * l1) * (O -- b);
draw(
  shift(axis_origin) * t_axis,
  arrow=Arrow3(size=3),
  L=Label("$\vec{t}_m$", position=EndPoint, align=2n-2t, fontsize(6pt))
);
draw(
  shift(axis_origin) * n_axis,
  arrow=Arrow3(size=3),
  L=Label("$\vec{n}_m$", position=EndPoint, align=n, fontsize(6pt))
);
draw(
  shift(axis_origin) * b_axis,
  arrow=Arrow3(size=3),
  L=Label("$\vec{b}_m$", position=EndPoint, align=2n-b, fontsize(6pt))
);


real l_x = l1 / 2.7;
triple Pl_x = Pl(l_x);
triple P_x = P(l_x);
triple Pn_x = Pn(l_x);
triple Pb_x = Pb(l_x);


dot(Pl_x, linewidth(2pt));

dot(P_x, linewidth(2pt));
label("$\vec{R}$", P_x, b+n);

draw(
  Pl_x -- P_x,
  arrow=Arrow3(size=4)
);

draw(
  Pl_x -- Pn_x, dashed,
  arrow=Arrow3(size=4),
  L=Label("$W^n$", position=MidPoint, align=3t+0.5b, fontsize(6pt))
);

draw(
  Pl_x -- Pb_x, dashed,
  arrow=Arrow3(size=4),
  L=Label("$W^b$", position=MidPoint, align=2t, fontsize(6pt))
);

draw(Pn_x -- P_x, dotted);
draw(Pb_x -- P_x, dotted);


// Angles

triple n_cor = Pn_x - Pl_x;
real n_cor_len = length(n_cor);
draw(Pn_x -- Pn_x + 0.5n_cor, dashed + gray);
draw(Pl_x -- Pl_x + 1.5*n_cor_len*n, dashed + gray);
draw(
  arc(Pl_x, Pl_x + 1.25*n_cor_len*n, Pl_x + n_cor),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\theta^b$", position=MidPoint, align=2n+t+0.5b, fontsize(6pt))
);

triple b_cor = Pb_x - Pl_x;
real b_cor_len = length(b_cor);
draw(Pb_x -- Pb_x + 0.5b_cor, dashed + gray);
draw(Pl_x -- Pl_x + 1.5*b_cor_len*b, dashed + gray);
draw(
  arc(Pl_x, Pl_x + 1.25*b_cor_len*b, Pl_x + b_cor),
  arrow=Arrow3(TeXHead2, size=1),
  L=Label("$\theta^n$", position=MidPoint, align=2.5b+0.5t-0.5n, fontsize(6pt))
);
