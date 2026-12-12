// Résolution de y'' + x y' + y = 0, y(0) = 1, y'(0) = 1 en Scilab.
// Exécution depuis la racine du dépôt :
//   scilab-cli -nb -nwni -f sources/scilab/edo.sce < /dev/null
// Mêmes méthodes, même grille et même solution exacte que la version Python.

funcprot(0);

// Système du premier ordre : u = [y ; y'],  u' = F(x, u)
function du = F(x, u)
    du = [u(2) ; -x*u(2) - u(1)];
endfunction

// Solution exacte : y = exp(-x^2/2) + sqrt(2) D(x/sqrt(2))   (D : Dawson)
function y = y_exacte(x)
    y = exp(-x.^2/2) + sqrt(2)*dawson(x/sqrt(2));
endfunction

// Un pas de chaque méthode
function u = pas_euler(x, u, h)
    u = u + h*F(x, u);
endfunction

function u = pas_rk2(x, u, h)            // point milieu
    k1 = F(x, u);
    k2 = F(x + h/2, u + h/2*k1);
    u = u + h*k2;
endfunction

function u = pas_rk4(x, u, h)
    k1 = F(x, u);
    k2 = F(x + h/2, u + h/2*k1);
    k3 = F(x + h/2, u + h/2*k2);
    k4 = F(x + h, u + h*k3);
    u = u + h/6*(k1 + 2*k2 + 2*k3 + k4);
endfunction

// Résolution sur [x0, xf] avec un pas h ; renvoie la grille et les états
function [x, U] = resoudre(methode, h, x0, xf, u0)
    if h <= 0 then
        error("le pas doit être strictement positif");
    end
    N = round((xf - x0)/h);
    if abs(N*h - (xf - x0)) > 1e-9*(xf - x0) then
        error("le pas ne divise pas l''intervalle");
    end
    x = x0 + h*(0:N);
    U = zeros(2, N+1);
    U(:, 1) = u0;
    for n = 1:N
        select methode
        case "euler" then U(:, n+1) = pas_euler(x(n), U(:, n), h);
        case "rk2"   then U(:, n+1) = pas_rk2(x(n), U(:, n), h);
        case "rk4"   then U(:, n+1) = pas_rk4(x(n), U(:, n), h);
        else error("méthode inconnue : " + methode);
        end
    end
endfunction

// ---------------------------------------------------------------
// 1. Valeurs en x = 2 avec h = 0.1
// ---------------------------------------------------------------
x0 = 0; xf = 2; u0 = [1; 1];
mprintf("Valeur exacte y(2) = %.10f\n", y_exacte(2));
methodes = ["euler", "rk2", "rk4"];
for m = methodes
    [x, U] = resoudre(m, 0.1, x0, xf, u0);
    mprintf("%-6s h=0.1  y(2) = %.10f   erreur max = %.3e\n", ..
            m, U(1, $), max(abs(U(1, :) - y_exacte(x))));
end

// ---------------------------------------------------------------
// 2. Ordre de convergence observé : p = log2(E(h)/E(h/2))
// ---------------------------------------------------------------
mprintf("\n%-8s %-12s %-12s %-12s\n", "h", "Euler", "RK2", "RK4");
pas = 0.2 ./ 2.^(0:5);
E = zeros(3, length(pas));
for j = 1:length(pas)
    for i = 1:3
        [x, U] = resoudre(methodes(i), pas(j), x0, xf, u0);
        E(i, j) = max(abs(U(1, :) - y_exacte(x)));
    end
    mprintf("%-8.5f %-12.3e %-12.3e %-12.3e\n", pas(j), E(1, j), E(2, j), E(3, j));
end
p = log2(E(:, 1:$-1) ./ E(:, 2:$));
mprintf("ordres observés (dernier raffinement) : Euler %.2f  RK2 %.2f  RK4 %.2f\n", ..
        p(1, $), p(2, $), p(3, $));

// ---------------------------------------------------------------
// 3. Contrôle secondaire avec le solveur intégré ode()
// ---------------------------------------------------------------
xs = 0:0.5:2;
Y = ode(u0, x0, xs, F);
mprintf("\node() : écart max avec la solution exacte = %.2e\n", max(abs(Y(1, :) - y_exacte(xs))));
exit;
