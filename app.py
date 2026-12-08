"""
Kalkulator Turunan dan Pemeriksaan Diferensiabilitas Fungsi (Kasus D)
Aplikasi web Streamlit berbasis Python dan SymPy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

X = sp.Symbol("x", real=True)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

SAFE_GLOBAL_DICT = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Mul": sp.Mul,
    "Add": sp.Add,
    "Pow": sp.Pow,
}

FORBIDDEN_FUNCTIONS_PATTERN = re.compile(
    r"\b(sin|cos|tan|csc|sec|cot|asin|acos|atan|sinh|cosh|tanh|"
    r"log|ln|exp|sqrt|cbrt|abs|floor|ceil|factorial|sign|diff|integrate|"
    r"limit|pi|oo|zoo|nan)\b",
    re.IGNORECASE,
)

ALLOWED_CHARS_PATTERN = re.compile(r"^[0-9x+\-*/^().\s]+$")



@dataclass
class PowerRuleSteps:
    expr: sp.Expr
    coeffs: List[sp.Expr]
    degree: int
    term_steps_latex: List[str]
    derivative: sp.Expr


@dataclass
class DerivativeResult:
    rule: str 
    rule_label: str
    rule_formula_latex: str
    original_expr: sp.Expr
    derivative_expr: sp.Expr
    steps_markdown_and_latex: List[Tuple[str, Optional[str]]] = field(default_factory=list)
    coeffs_info: dict = field(default_factory=dict)
    domain_excluded_points: List[sp.Expr] = field(default_factory=list)
    is_quotient: bool = False
    u_expr: Optional[sp.Expr] = None
    v_expr: Optional[sp.Expr] = None
    u_prime: Optional[sp.Expr] = None
    v_prime: Optional[sp.Expr] = None


@dataclass
class PiecewiseResult:
    left_expr: sp.Expr
    right_expr: sp.Expr
    point: sp.Expr
    left_coeffs: List[sp.Expr]
    right_coeffs: List[sp.Expr]
    f_at_point: sp.Expr
    left_limit: sp.Expr
    right_limit: sp.Expr
    is_continuous: bool
    left_deriv_steps: PowerRuleSteps
    right_deriv_steps: PowerRuleSteps
    left_deriv_at_point: sp.Expr
    right_deriv_at_point: sp.Expr
    is_differentiable: bool
    reason: str



def _to_exact_number(val: float | int | sp.Expr) -> sp.Expr:
    """Konversi angka float/int menjadi angka eksak SymPy (Integer/Rational)."""
    if isinstance(val, sp.Expr):
        return val
    if isinstance(val, int):
        return sp.Integer(val)
    rat = sp.Rational(str(val))
    return sp.Integer(rat) if rat.q == 1 else rat


def _convert_floats_to_rationals(expr: sp.Expr) -> sp.Expr:
    """Ganti bilangan Float di dalam ekspresi SymPy dengan Rational eksak."""
    floats = list(expr.atoms(sp.Float))
    if not floats:
        return expr
    replacements = {f: _to_exact_number(float(f)) for f in floats}
    return expr.xreplace(replacements)


def _format_coeff_term(coeff: sp.Expr, power: int) -> str:
    """Format satu suku c*x^n dalam LaTeX yang bersih."""
    term = coeff * (X**power)
    return sp.latex(term)


def _wrap_parens_if_needed(expr: sp.Expr) -> str:
    """Beri tanda kurung di sekitar ekspresi LaTeX agar substitusi selalu jelas."""
    return rf"\left({sp.latex(expr)}\right)"


def _sanitize_and_parse(raw_input: str) -> sp.Expr:
    """
    Memvalidasi string input secara aman lalu mem-parsing menggunakan
    sympy.parsing.sympy_parser.parse_expr (tanpa eksekusi kode arbitrer).
    Mengembalikan ekspresi SymPy dengan evaluate=False untuk mempertahankan struktur asli.
    """
    if raw_input is None or not raw_input.strip():
        raise ValueError("Input fungsi tidak boleh kosong. Masukkan ekspresi polinomial dalam variabel x.")

    text = raw_input.strip()

    text = text.replace("−", "-").replace("–", "-").replace("×", "*").replace("·", "*")

    if "__" in text or ";" in text or "=" in text:
        raise ValueError(
            "Input mengandung karakter atau sintaks yang tidak diizinkan. "
            "Masukkan hanya ekspresi matematika dalam variabel x."
        )

    fn_match = FORBIDDEN_FUNCTIONS_PATTERN.search(text)
    if fn_match:
        bad_fn = fn_match.group(1)
        raise ValueError(
            f"Fungsi non-polinomial '{bad_fn}' tidak didukung. "
            "Aplikasi ini hanya menerima polinomial berderajat maksimal 2 dengan variabel x "
            "(bukan trigonometri, logaritma, eksponen, atau akar)."
        )


    if not ALLOWED_CHARS_PATTERN.match(text):
        letters = sorted(set(re.findall(r"[A-Za-z]+", text)) - {"x"})
        if letters:
            hint = ", ".join(f"'{s}'" for s in letters)
            raise ValueError(
                f"Simbol/variabel tidak valid terdeteksi ({hint}). "
                "Batasi simbol hanya pada variabel huruf kecil 'x' dan operator +, -, *, /, ^."
            )
        raise ValueError(
            "Input mengandung karakter yang tidak valid. "
            "Gunakan hanya angka, variabel x, tanda kurung, dan operator +, -, *, /, ^."
        )

    try:
        expr_raw = parse_expr(
            text,
            local_dict={"x": X},
            global_dict=SAFE_GLOBAL_DICT,
            transformations=TRANSFORMATIONS,
            evaluate=False,
        )
    except Exception as exc:
        raise ValueError(
            f"Ekspresi matematika tidak dapat dibaca: '{raw_input}'. "
            "Periksa kembali tanda kurung atau operator (contoh valid: 4x^2 + 3x - 2)."
        ) from exc

    if not isinstance(expr_raw, sp.Basic):
        raise ValueError("Ekspresi yang dimasukkan bukan ekspresi matematika yang valid.")

    other_symbols = expr_raw.free_symbols - {X}
    if other_symbols:
        names = ", ".join(sorted(str(s) for s in other_symbols))
        raise ValueError(
            f"Hanya variabel 'x' yang diizinkan, namun ditemukan simbol lain: {names}."
        )

    if expr_raw.atoms(sp.Function):
        raise ValueError(
            "Fungsi non-polinomial tidak didukung. Masukkan hanya polinomial dalam variabel x berderajat maksimal 2."
        )

    for pow_node in expr_raw.atoms(sp.Pow):
        base_node, exp_node = pow_node.args
        exp_eval = sp.simplify(_convert_floats_to_rationals(exp_node))

        if X in exp_eval.free_symbols:
            raise ValueError(
                "Fungsi eksponensial (variabel x berada pada pangkat) tidak didukung. "
                "Hanya polinomial berderajat maksimal 2 yang diperbolehkan."
            )

        if not exp_eval.is_integer:
            raise ValueError(
                "Fungsi akar atau pangkat non-bulat tidak didukung. "
                "Hanya polinomial dengan pangkat bilangan bulat (derajat maksimal 2) yang diperbolehkan."
            )

        if exp_eval < 0:
            base_eval = sp.simplify(_convert_floats_to_rationals(base_node))
            if base_eval == 0:
                raise ValueError(
                    "Penyebut bernilai 0 secara konstan. Pembagian dengan nol tidak terdefinisi."
                )

    return _convert_floats_to_rationals(expr_raw)


def _extract_polynomial_info(expr: sp.Expr, role_name: str = "Fungsi") -> Tuple[sp.Expr, List[sp.Expr], int]:
    """
    Memvalidasi bahwa `expr` adalah polinomial dalam variabel `x` berderajat maksimal 2,
    lalu mengembalikan (expr_terexpand, daftar_koefisien_all_coeffs, derajat).
    """
    evaluated = sp.expand(expr)
    if evaluated.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValueError(
            f"{role_name} menghasilkan bentuk tak terdefinisi (pembagian dengan nol)."
        )

    if evaluated.free_symbols - {X}:
        raise ValueError(f"{role_name} hanya boleh menggunakan variabel 'x'.")

    if not evaluated.is_polynomial(X):
        raise ValueError(
            f"{role_name} bukan merupakan polinomial dalam variabel x. "
            "Hanya polinomial berderajat maksimal 2 yang diperbolehkan."
        )

    poly = sp.Poly(evaluated, X)
    coeffs: List[sp.Expr] = list(poly.all_coeffs())
    degree = 0 if evaluated == 0 else int(poly.degree())

    if degree > 2:
        raise ValueError(
            f"{role_name} memiliki derajat {degree} (pangkat > 2). "
            "Aplikasi ini hanya mendukung polinomial berderajat maksimal 2."
        )

    return evaluated, coeffs, degree


def compute_power_rule_steps(poly_expr: sp.Expr, role_name: str = "Fungsi") -> PowerRuleSteps:
    """
    Menghitung turunan polinomial berderajat <= 2 secara eksplisit
    menggunakan daftar koefisien dari sympy.Poly(expr, x).all_coeffs().
    """
    expanded, coeffs, degree = _extract_polynomial_info(poly_expr, role_name=role_name)
    d = len(coeffs) - 1 

    term_steps_latex: List[str] = []
    deriv_terms: List[sp.Expr] = []

    if expanded == 0:
        term_steps_latex.append(r"\frac{d}{dx}(0) = 0")
        return PowerRuleSteps(
            expr=expanded,
            coeffs=coeffs,
            degree=0,
            term_steps_latex=term_steps_latex,
            derivative=sp.Integer(0),
        )

    for idx, coeff in enumerate(coeffs):
        power = d - idx
        if coeff == 0:
            continue

        term_latex = _format_coeff_term(coeff, power)
        if power == 0:
            term_steps_latex.append(rf"\frac{{d}}{{dx}}\left({term_latex}\right) = 0")
            deriv_terms.append(sp.Integer(0))
        elif power == 1:
            deriv_term = coeff
            term_steps_latex.append(
                rf"\frac{{d}}{{dx}}\left({term_latex}\right) = {sp.latex(coeff)} \cdot 1 \cdot x^{{1-1}} = {sp.latex(deriv_term)}"
            )
            deriv_terms.append(deriv_term)
        else:
            deriv_term = coeff * power * (X ** (power - 1))
            term_steps_latex.append(
                rf"\frac{{d}}{{dx}}\left({term_latex}\right) = {sp.latex(coeff)} \cdot {power} x^{{{power}-1}} = {sp.latex(deriv_term)}"
            )
            deriv_terms.append(deriv_term)

    derivative = sp.expand(sum(deriv_terms, sp.Integer(0)))
    return PowerRuleSteps(
        expr=expanded,
        coeffs=coeffs,
        degree=degree,
        term_steps_latex=term_steps_latex,
        derivative=derivative,
    )


def _flatten_mul_factors(expr: sp.Expr) -> List[sp.Expr]:
    """Meratakan perkalian bersarang pada level teratas (tanpa mengekspansi penjumlahan)."""
    if isinstance(expr, sp.Mul):
        factors: List[sp.Expr] = []
        for arg in expr.args:
            factors.extend(_flatten_mul_factors(arg))
        return factors
    return [expr]



def analyze_derivative(raw_input: str) -> DerivativeResult:
    """
    Mem-parsing, mengklasifikasi aturan (pangkat / hasil kali / hasil bagi),
    memvalidasi polinomial derajat <= 2 dan penyebut, serta menyusun langkah penyelesaian.
    """
    expr_raw = _sanitize_and_parse(raw_input)

    if isinstance(expr_raw, (sp.Mul, sp.Pow)):
        top_factors = _flatten_mul_factors(expr_raw)
        num_factors: List[sp.Expr] = []
        den_factors: List[sp.Expr] = []

        for fac in top_factors:
            if isinstance(fac, sp.Pow):
                base_node, exp_node = fac.args
                exp_val = sp.simplify(exp_node)
                if exp_val.is_integer and exp_val < 0:
                    pos_exp = int(-exp_val)
                    den_factors.append(base_node if pos_exp == 1 else base_node**pos_exp)
                    continue
            num_factors.append(fac)

        if den_factors:
            v_candidate = sp.Mul(*den_factors) if len(den_factors) > 1 else den_factors[0]
            v_eval = sp.expand(v_candidate)

            if sp.simplify(v_eval) == 0:
                raise ValueError(
                    "Penyebut v(x) bernilai 0 secara konstan. Pembagian dengan nol tidak diperbolehkan."
                )

            if X in v_eval.free_symbols:
                u_candidate = sp.Mul(*num_factors) if num_factors else sp.Integer(1)
                u_steps = compute_power_rule_steps(u_candidate, role_name="Pembilang u(x)")
                v_steps = compute_power_rule_steps(v_eval, role_name="Penyebut v(x)")

                u_expr = u_steps.expr
                v_expr = v_steps.expr
                u_prime = u_steps.derivative
                v_prime = v_steps.derivative

                real_roots_set = sp.solveset(v_expr, X, domain=sp.S.Reals)
                excluded_points: List[sp.Expr] = []
                if isinstance(real_roots_set, sp.FiniteSet):
                    excluded_points = sorted(list(real_roots_set), key=lambda r: float(r.evalf()))

                term1 = sp.expand(u_prime * v_expr)
                term2 = sp.expand(u_expr * v_prime)
                numer_final = sp.expand(term1 - term2)
                denom_squared = v_expr**2
                deriv_final = sp.Integer(0) if numer_final == 0 else numer_final / denom_squared
                orig_display = sp.Mul(u_expr, sp.Pow(v_expr, -1, evaluate=False), evaluate=False)

                steps: List[Tuple[str, Optional[str]]] = [
                    (
                        "**Langkah 1 — Identifikasi komponen pembilang $u(x)$ dan penyebut $v(x)$:**",
                        rf"u(x) = {sp.latex(u_expr)}, \quad v(x) = {sp.latex(v_expr)}",
                    ),
                    (
                        f"**Langkah 2 — Turunkan $u(x)$ dengan aturan pangkat** (koefisien `{[str(c) for c in u_steps.coeffs]}`):",
                        r" \\ ".join(u_steps.term_steps_latex) + rf" \implies u'(x) = {sp.latex(u_prime)}",
                    ),
                    (
                        f"**Langkah 3 — Turunkan $v(x)$ dengan aturan pangkat** (koefisien `{[str(c) for c in v_steps.coeffs]}`):",
                        r" \\ ".join(v_steps.term_steps_latex) + rf" \implies v'(x) = {sp.latex(v_prime)}",
                    ),
                    (
                        "**Langkah 4 — Substitusikan ke rumus aturan hasil bagi:**",
                        rf"f'(x) = \frac{{{_wrap_parens_if_needed(u_prime)}{_wrap_parens_if_needed(v_expr)} - {_wrap_parens_if_needed(u_expr)}{_wrap_parens_if_needed(v_prime)}}}{{\left({sp.latex(v_expr)}\right)^2}}",
                    ),
                    (
                        "**Langkah 5 — Jabarkan dan sederhanakan pembilang:**",
                        rf"f'(x) = \frac{{\left({sp.latex(term1)}\right) - \left({sp.latex(term2)}\right)}}{{\left({sp.latex(v_expr)}\right)^2}} = \frac{{{sp.latex(numer_final)}}}{{\left({sp.latex(v_expr)}\right)^2}}",
                    ),
                ]

                return DerivativeResult(
                    rule="quotient",
                    rule_label="Aturan Hasil Bagi",
                    rule_formula_latex=r"\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}, \quad v(x) \neq 0",
                    original_expr=orig_display,
                    derivative_expr=deriv_final,
                    steps_markdown_and_latex=steps,
                    coeffs_info={"u": u_steps.coeffs, "v": v_steps.coeffs},
                    domain_excluded_points=excluded_points,
                    is_quotient=True,
                    u_expr=u_expr,
                    v_expr=v_expr,
                    u_prime=u_prime,
                    v_prime=v_prime,
                )


        if not den_factors or all(X not in df.free_symbols for df in den_factors):
            const_factors: List[sp.Expr] = []
            var_factors: List[sp.Expr] = []

            for fac in top_factors:
                if X in fac.free_symbols:
                    var_factors.append(fac)
                else:
                    const_factors.append(fac)

            if len(var_factors) == 2:
                const_mult = sp.Mul(*const_factors) if const_factors else sp.Integer(1)
                u_candidate = sp.expand(const_mult * var_factors[0])
                v_candidate = sp.expand(var_factors[1])

                u_steps = compute_power_rule_steps(u_candidate, role_name="Faktor pertama u(x)")
                v_steps = compute_power_rule_steps(v_candidate, role_name="Faktor kedua v(x)")

                u_expr = u_steps.expr
                v_expr = v_steps.expr
                u_prime = u_steps.derivative
                v_prime = v_steps.derivative

                part1 = sp.expand(u_prime * v_expr)
                part2 = sp.expand(u_expr * v_prime)
                deriv_final = sp.expand(part1 + part2)
                orig_display = sp.Mul(u_expr, v_expr, evaluate=False)

                steps = [
                    (
                        "**Langkah 1 — Identifikasi faktor $u(x)$ dan $v(x)$:**",
                        rf"u(x) = {sp.latex(u_expr)}, \quad v(x) = {sp.latex(v_expr)}",
                    ),
                    (
                        f"**Langkah 2 — Turunkan $u(x)$ dengan aturan pangkat** (koefisien `{[str(c) for c in u_steps.coeffs]}`):",
                        r" \\ ".join(u_steps.term_steps_latex) + rf" \implies u'(x) = {sp.latex(u_prime)}",
                    ),
                    (
                        f"**Langkah 3 — Turunkan $v(x)$ dengan aturan pangkat** (koefisien `{[str(c) for c in v_steps.coeffs]}`):",
                        r" \\ ".join(v_steps.term_steps_latex) + rf" \implies v'(x) = {sp.latex(v_prime)}",
                    ),
                    (
                        "**Langkah 4 — Substitusikan ke rumus aturan hasil kali:**",
                        rf"f'(x) = {_wrap_parens_if_needed(u_prime)}{_wrap_parens_if_needed(v_expr)} + {_wrap_parens_if_needed(u_expr)}{_wrap_parens_if_needed(v_prime)}",
                    ),
                    (
                        "**Langkah 5 — Jabarkan dan sederhanakan:**",
                        rf"f'(x) = \left({sp.latex(part1)}\right) + \left({sp.latex(part2)}\right) = {sp.latex(deriv_final)}",
                    ),
                ]

                return DerivativeResult(
                    rule="product",
                    rule_label="Aturan Hasil Kali",
                    rule_formula_latex=r"(uv)' = u'v + uv'",
                    original_expr=orig_display,
                    derivative_expr=deriv_final,
                    steps_markdown_and_latex=steps,
                    coeffs_info={"u": u_steps.coeffs, "v": v_steps.coeffs},
                    u_expr=u_expr,
                    v_expr=v_expr,
                    u_prime=u_prime,
                    v_prime=v_prime,
                )

            if len(var_factors) > 2:
                raise ValueError(
                    "Terdeteksi lebih dari dua faktor polinomial. "
                    "Masukkan polinomial tunggal, hasil kali dua polinomial, atau hasil bagi dua polinomial "
                    "(masing-masing berderajat maksimal 2)."
                )

    power_steps = compute_power_rule_steps(expr_raw, role_name="Fungsi f(x)")
    coeff_str_list = [str(c) for c in power_steps.coeffs]

    steps = [
        (
            f"**Langkah 1 — Ekstrak koefisien polinomial** (dari pangkat tertinggi $x^{power_steps.degree}$ hingga konstanta): `{coeff_str_list}`",
            rf"f(x) = {sp.latex(power_steps.expr)}",
        ),
        (
            "**Langkah 2 — Terapkan aturan pangkat pada setiap suku:**",
            r" \\ ".join(power_steps.term_steps_latex),
        ),
        (
            "**Langkah 3 — Gabungkan hasil turunan tiap suku:**",
            rf"f'(x) = {sp.latex(power_steps.derivative)}",
        ),
    ]

    return DerivativeResult(
        rule="power",
        rule_label="Aturan Pangkat",
        rule_formula_latex=r"\frac{d}{dx}(x^n) = nx^{n-1}",
        original_expr=power_steps.expr,
        derivative_expr=power_steps.derivative,
        steps_markdown_and_latex=steps,
        coeffs_info={"f": power_steps.coeffs},
    )



def analyze_piecewise_differentiability(
    left_raw: str,
    right_raw: str,
    point_value: float | int,
) -> PiecewiseResult:
    """
    Memeriksa kekontinuan dan diferensiabilitas fungsi potongan dua cabang
    (x < a dan x >= a) pada titik sambung x = a.
    """
    left_parsed = _sanitize_and_parse(left_raw)
    right_parsed = _sanitize_and_parse(right_raw)

    left_steps = compute_power_rule_steps(left_parsed, role_name="Cabang kiri (x < a)")
    right_steps = compute_power_rule_steps(right_parsed, role_name="Cabang kanan (x >= a)")

    a = _to_exact_number(point_value)

    f_left = left_steps.expr
    f_right = right_steps.expr

    f_at_point = sp.simplify(f_right.subs(X, a))

    left_limit = sp.limit(f_left, X, a, dir="-")
    right_limit = sp.limit(f_right, X, a, dir="+")
    is_continuous = (
        sp.simplify(left_limit - right_limit) == 0
        and sp.simplify(right_limit - f_at_point) == 0
    )

    left_deriv_at_point = sp.simplify(left_steps.derivative.subs(X, a))
    right_deriv_at_point = sp.simplify(right_steps.derivative.subs(X, a))

    a_str = sp.latex(a)
    if not is_continuous:
        is_differentiable = False
        reason = (
            f"Fungsi **tidak kontinu** di $x = {a_str}$ karena "
            f"limit kiri $= {sp.latex(left_limit)}$ dan limit kanan $= {sp.latex(right_limit)}$. "
            f"Karena kekontinuan merupakan syarat perlu diferensiabilitas, "
            f"fungsi **tidak diferensiabel** di $x = {a_str}$."
        )
    elif sp.simplify(left_deriv_at_point - right_deriv_at_point) != 0:
        is_differentiable = False
        reason = (
            f"Fungsi **kontinu** di $x = {a_str}$ "
            f"($f({a_str}) = \\lim_{{x \\to {a_str}^-}} f(x) = \\lim_{{x \\to {a_str}^+}} f(x) = {sp.latex(f_at_point)}$), "
            f"namun **tidak diferensiabel** karena turunan kiri $= {sp.latex(left_deriv_at_point)}$ "
            f"dan turunan kanan $= {sp.latex(right_deriv_at_point)}$ ($f'_-({a_str}) \\neq f'_+({a_str})$)."
        )
    else:
        is_differentiable = True
        reason = (
            f"Fungsi **kontinu** di $x = {a_str}$ "
            f"($f({a_str}) = \\lim_{{x \\to {a_str}^-}} f(x) = \\lim_{{x \\to {a_str}^+}} f(x) = {sp.latex(f_at_point)}$) "
            f"dan memiliki turunan satu sisi yang sama: "
            f"turunan kiri $= {sp.latex(left_deriv_at_point)}$ dan turunan kanan $= {sp.latex(right_deriv_at_point)}$ "
            f"($f'_-({a_str}) = f'_+({a_str}) = {sp.latex(left_deriv_at_point)}$)."
        )

    return PiecewiseResult(
        left_expr=f_left,
        right_expr=f_right,
        point=a,
        left_coeffs=left_steps.coeffs,
        right_coeffs=right_steps.coeffs,
        f_at_point=f_at_point,
        left_limit=left_limit,
        right_limit=right_limit,
        is_continuous=is_continuous,
        left_deriv_steps=left_steps,
        right_deriv_steps=right_steps,
        left_deriv_at_point=left_deriv_at_point,
        right_deriv_at_point=right_deriv_at_point,
        is_differentiable=is_differentiable,
        reason=reason,
    )



def _set_tab1_preset(expr_str: str) -> None:
    st.session_state["tab1_expr_input"] = expr_str


def _set_tab2_preset(left_str: str, right_str: str, point_val: float) -> None:
    st.session_state["tab2_left_input"] = left_str
    st.session_state["tab2_right_input"] = right_str
    st.session_state["tab2_point_input"] = float(point_val)


SVG_DOODLES = {
    "curve": (
        '<svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '<path d="M5 27C10 27 14 11 29 9" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M9 21L26 10" stroke="#1F1E1A" stroke-width="1.5" stroke-dasharray="3 3" stroke-linecap="round"/>'
        '<circle cx="17.5" cy="15.5" r="3.2" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        "</svg>"
    ),
    "power": (
        '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '<path d="M6 28C9 15 14 9 18 9C22 9 27 15 30 28" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M11 10L25 10" stroke="#1F1E1A" stroke-width="1.6" stroke-linecap="round"/>'
        '<circle cx="18" cy="10" r="3.4" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        "</svg>"
    ),
    "product": (
        '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '<rect x="5" y="9" width="11" height="18" rx="4" fill="#FAF9F5" stroke="#1F1E1A" stroke-width="1.8"/>'
        '<rect x="20" y="9" width="11" height="18" rx="4" fill="#FAF9F5" stroke="#1F1E1A" stroke-width="1.8"/>'
        '<circle cx="18" cy="18" r="4.2" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        '<path d="M16.4 16.4L19.6 19.6M19.6 16.4L16.4 19.6" stroke="#1F1E1A" stroke-width="1.5" stroke-linecap="round"/>'
        "</svg>"
    ),
    "quotient": (
        '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '<rect x="9" y="5" width="18" height="9" rx="4" fill="#FAF9F5" stroke="#1F1E1A" stroke-width="1.8"/>'
        '<path d="M6 18H30" stroke="#1F1E1A" stroke-width="2" stroke-linecap="round"/>'
        '<rect x="9" y="22" width="18" height="9" rx="4" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.8"/>'
        "</svg>"
    ),
    "piecewise": (
        '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '<path d="M5 26C9 26 13 21 17 15" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M19 15L31 11" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="18" cy="15" r="3.4" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.7"/>'
        '<path d="M18 21V30" stroke="#1F1E1A" stroke-width="1.4" stroke-dasharray="2.5 2.5" stroke-linecap="round"/>'
        "</svg>"
    ),
    "point": (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<path d="M4 22H28" stroke="#1F1E1A" stroke-width="1.7" stroke-linecap="round"/>'
        '<path d="M16 10V25" stroke="#1F1E1A" stroke-width="1.5" stroke-dasharray="2.5 2.5" stroke-linecap="round"/>'
        '<circle cx="16" cy="10" r="4" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.7"/>'
        "</svg>"
    ),
    "limit": (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<path d="M4 16H12M10 12L13 16L10 20" stroke="#1F1E1A" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M28 16H20M22 12L19 16L22 20" stroke="#1F1E1A" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="16" cy="16" r="2.8" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        "</svg>"
    ),
    "slope_left": (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<path d="M5 24C10 24 14 18 19 9" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M7 20L22 11" stroke="#1F1E1A" stroke-width="1.5" stroke-linecap="round"/>'
        '<circle cx="14" cy="16" r="3" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        "</svg>"
    ),
    "slope_right": (
        '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
        '<path d="M8 23L27 10" stroke="#1F1E1A" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="18" cy="16" r="3" fill="#F5E269" stroke="#1F1E1A" stroke-width="1.6"/>'
        '<path d="M23 10H27V14" stroke="#1F1E1A" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    ),
}


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Latar kanvas cream alabaster ala Gaia */
        .stApp,
        [data-testid="stAppViewContainer"] {
            background-color: #F4F3EE;
            color: #1F1E1A;
        }
        [data-testid="stHeader"] {
            background-color: rgba(244, 243, 238, 0.85);
            backdrop-filter: blur(8px);
        }
        .block-container {
            max-width: 780px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }

        /* Tipografi umum */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
            color: #1F1E1A;
            letter-spacing: -0.02em;
        }
        .stApp p, .stApp label, .stApp li {
            color: #1F1E1A;
        }
        [data-testid="stCaptionContainer"] p {
            color: #6E6B60 !important;
            font-size: 0.9rem !important;
        }

        /* Header Brand Gaia */
        .gaia-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.9rem;
        }
        .gaia-brand {
            font-size: 1.95rem;
            font-weight: 900;
            letter-spacing: -0.05em;
            color: #1F1E1A;
            line-height: 1;
        }
        .gaia-avatar {
            width: 42px;
            height: 42px;
            border-radius: 999px;
            background-color: #CFE4C1;
            color: #1F2D19;
            font-weight: 700;
            font-size: 0.88rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border: 1px solid #BCD4AC;
        }
        .gaia-hero {
            margin-bottom: 1rem;
        }
        .gaia-eyebrow {
            font-size: 0.85rem;
            font-weight: 600;
            color: #6E6B60;
            margin-bottom: 0.25rem;
        }
        .gaia-title {
            font-size: 2.05rem;
            font-weight: 700;
            color: #1F1E1A;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0;
        }
        .gaia-subtitle {
            font-size: 1.02rem;
            color: #6E6B60;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        .gaia-pill-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            background-color: #E6E4DB;
            border: 1px solid #DAD7CB;
            border-radius: 18px;
            padding: 0.65rem 1rem;
            margin-bottom: 1.15rem;
        }
        .gaia-pill-left {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-width: 0;
        }
        .gaia-pill-text {
            font-size: 0.9rem;
            color: #4A473E;
        }
        .gaia-pill-text strong {
            color: #1F1E1A;
        }
        .gaia-pill-tag {
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            background-color: #FAF9F5;
            color: #1F1E1A;
            border: 1px solid #D8D5C9;
            white-space: nowrap;
        }

        /* Floating Pill Tab Bar dengan aktif butter-yellow */
        [data-testid="stTabs"] [role="tablist"] {
            background-color: #FAF9F5;
            border: 1px solid #E2DFD3;
            border-radius: 999px;
            padding: 6px;
            gap: 6px;
            box-shadow: 0 8px 24px rgba(31, 30, 26, 0.06);
            margin-bottom: 1.1rem;
        }
        [data-testid="stTabs"] button[role="tab"] {
            border-radius: 999px !important;
            padding: 0.55rem 1.1rem !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            color: #6E6B60 !important;
            background-color: transparent !important;
            border: none !important;
            transition: all 0.18s ease;
        }
        [data-testid="stTabs"] button[role="tab"]:hover {
            color: #1F1E1A !important;
            background-color: #EFECE2 !important;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background-color: #F5E269 !important;
            color: #1F1E1A !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 8px rgba(31, 30, 26, 0.08);
        }
        [data-baseweb="tab-highlight"],
        [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Kartu Container Oat-Beige (st.container(border=True)) */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #E6E4DB;
            border: 1px solid #DAD7CB !important;
            border-radius: 22px !important;
            padding: 0.55rem 0.7rem !important;
            box-shadow: 0 2px 10px rgba(31, 30, 26, 0.03);
        }

        /* Tombol Preset Taktil Oat-Beige */
        .stButton > button {
            background-color: #E6E4DB !important;
            color: #1F1E1A !important;
            border: 1px solid #D5D2C5 !important;
            border-radius: 18px !important;
            padding: 0.65rem 0.9rem !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            transition: all 0.16s ease !important;
            box-shadow: 0 1px 4px rgba(31, 30, 26, 0.04) !important;
        }
        .stButton > button:hover {
            background-color: #FAF9F5 !important;
            border-color: #1F1E1A !important;
            transform: translateY(-1px);
        }
        .stButton > button:active {
            background-color: #F5E269 !important;
            transform: translateY(0);
        }

        /* Input Creamy White */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input {
            background-color: #FAF9F5 !important;
            color: #1F1E1A !important;
            border: 1.5px solid #D8D5C9 !important;
            border-radius: 16px !important;
            padding: 0.55rem 0.85rem !important;
            font-weight: 500 !important;
        }
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus {
            border-color: #1F1E1A !important;
            box-shadow: 0 0 0 2px rgba(245, 226, 105, 0.55) !important;
        }

        /* Kartu LaTeX di dalam Container */
        [data-testid="stLatex"] {
            background-color: #FAF9F5;
            border: 1px solid #E2DFD3;
            border-radius: 16px;
            padding: 0.65rem 1rem;
            margin: 0.35rem 0 0.55rem 0;
            overflow-x: auto;
        }

        /* Alert Organik (Success, Warning, Error, Info) */
        [data-testid="stAlert"] {
            border-radius: 18px !important;
            border-width: 1px !important;
        }

        /* Header Kartu Aturan + Bento Summary Grid */
        .gaia-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
        }
        .gaia-card-head-left {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .gaia-rule-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.28rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
            background-color: #F5E269;
            color: #1F1E1A;
            border: 1px solid #E0CA4B;
        }
        .gaia-circle-badge {
            width: 34px;
            height: 34px;
            border-radius: 999px;
            background-color: #FAF9F5;
            border: 1px solid #D8D5C9;
            color: #1F1E1A;
            font-weight: 700;
            font-size: 0.95rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            shrink: 0;
        }

        .gaia-bento-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }
        @media (max-width: 600px) {
            .gaia-bento-grid {
                grid-template-columns: 1fr;
            }
        }
        .gaia-bento-tile {
            background-color: #E6E4DB;
            border: 1px solid #DAD7CB;
            border-radius: 22px;
            padding: 0.95rem 1.1rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.65rem;
        }
        .gaia-bento-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .gaia-bento-bottom {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 0.5rem;
        }
        .gaia-bento-label {
            font-size: 0.98rem;
            font-weight: 700;
            color: #1F1E1A;
            line-height: 1.2;
        }
        .gaia-bento-sub {
            font-size: 0.8rem;
            color: #6E6B60;
            margin-top: 0.15rem;
        }
        .gaia-bento-val {
            font-size: 1.65rem;
            font-weight: 800;
            color: #1F1E1A;
            line-height: 1;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .gaia-bento-unit {
            font-size: 0.82rem;
            font-weight: 600;
            color: #6E6B60;
            margin-left: 0.15rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_tab_derivative() -> None:
    st.subheader("Kalkulator Turunan Pertama")
    st.caption(
        "Mendukung polinomial tunggal, hasil kali dua polinomial, dan hasil bagi dua polinomial "
        "dengan variabel **x** berderajat maksimal **2**."
    )

    st.markdown("**Preset Kasus Uji Wajib (1-klik):**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.button(
            "Contoh 1 (Aturan Pangkat)",
            on_click=_set_tab1_preset,
            args=("4x^2 + 3x - 2",),
            use_container_width=True,
        )
    with c2:
        st.button(
            "Contoh 2 (Aturan Hasil Kali)",
            on_click=_set_tab1_preset,
            args=("(2x + 1)(x - 3)",),
            use_container_width=True,
        )
    with c3:
        st.button(
            "Contoh 3 (Aturan Hasil Bagi)",
            on_click=_set_tab1_preset,
            args=("(x + 1)/(x - 2)",),
            use_container_width=True,
        )

    expr_text = st.text_input(
        "Masukkan fungsi f(x):",
        key="tab1_expr_input",
        placeholder="Contoh: 4x^2 + 3x - 2, (2x + 1)(x - 3), atau (x + 1)/(x - 2)",
        help="Gunakan variabel x. Perkalian implisit (4x^2) dan tanda pangkat (^) didukung otomatis.",
    )

    if not expr_text.strip():
        st.info("Masukkan ekspresi fungsi $f(x)$ atau pilih salah satu tombol preset di atas.")
        return

    try:
        res = analyze_derivative(expr_text)
    except ValueError as err:
        st.error(f"**Input tidak valid:** {err}")
        return

    rule_doodle = SVG_DOODLES.get(res.rule, SVG_DOODLES["power"])

    # Tampilkan fungsi terbaca & aturan yang teridentifikasi dalam kartu Bento oat-beige
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="gaia-card-head">
                <div class="gaia-card-head-left">
                    {rule_doodle}
                    <span class="gaia-rule-pill">{res.rule_label}</span>
                </div>
                <span class="gaia-circle-badge" title="Aturan Teridentifikasi">f'</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Fungsi yang dimasukkan:**")
        st.latex(rf"f(x) = {sp.latex(res.original_expr)}")

        st.markdown("**Rumus aturan yang digunakan:**")
        st.latex(res.rule_formula_latex)

        # Peringatan domain untuk fungsi pecahan
        if res.is_quotient:
            if res.domain_excluded_points:
                pts_neq_latex = ", ".join(rf"x \neq {sp.latex(pt)}" for pt in res.domain_excluded_points)
                pts_plain = ", ".join(f"$x = {sp.latex(pt)}$" for pt in res.domain_excluded_points)
                st.warning(
                    f"**Peringatan Domain:** Penyebut $v(x) = {sp.latex(res.v_expr)} = 0$ pada {pts_plain}. "
                    f"Oleh karena itu, **fungsi dan turunannya tidak terdefinisi pada {pts_plain}**."
                )
                st.latex(rf"\text{{Domain: }} x \in \mathbb{{R}}, \quad {pts_neq_latex}")
            else:
                st.info(
                    f"Penyebut $v(x) = {sp.latex(res.v_expr)}$ tidak memiliki akar real, "
                    "sehingga fungsi dan turunannya terdefinisi untuk semua $x \\in \\mathbb{R}$."
                )

    # Langkah penyelesaian runtut
    with st.container(border=True):
        st.markdown("#### Langkah Penyelesaian")
        for desc_md, eq_latex in res.steps_markdown_and_latex:
            st.markdown(desc_md)
            if eq_latex:
                st.latex(eq_latex)

    # Hasil akhir menonjol
    st.success("**Hasil Akhir Turunan Pertama:**")
    if res.is_quotient and res.v_expr is not None:
        numer_simplified = sp.expand(res.u_prime * res.v_expr - res.u_expr * res.v_prime)
        if numer_simplified == 0:
            st.latex(r"f'(x) = 0")
        else:
            st.latex(rf"f'(x) = \frac{{{sp.latex(numer_simplified)}}}{{\left({sp.latex(res.v_expr)}\right)^2}}")
    else:
        st.latex(rf"f'(x) = {sp.latex(res.derivative_expr)}")


def _render_tab_piecewise() -> None:
    st.subheader("Pemeriksaan Diferensiabilitas Fungsi Potongan")
    st.caption(
        "Periksa kekontinuan dan diferensiabilitas fungsi potongan dua cabang (polinomial linear atau kuadrat) "
        "pada titik sambung $x = a$."
    )

    st.markdown("**Preset Kasus Uji Wajib (1-klik):**")
    p1, p2 = st.columns(2)
    with p1:
        st.button(
            "Contoh Diferensiabel (x = 1)",
            on_click=_set_tab2_preset,
            args=("x^2", "2x - 1", 1.0),
            use_container_width=True,
        )
    with p2:
        st.button(
            "Contoh Tidak Diferensiabel (x = 1)",
            on_click=_set_tab2_preset,
            args=("x^2", "3x - 2", 1.0),
            use_container_width=True,
        )

    col_left, col_right, col_point = st.columns([2, 2, 1.3])
    with col_left:
        left_text = st.text_input(
            "Cabang 1 (untuk x < a):",
            key="tab2_left_input",
            placeholder="Contoh: x^2",
        )
    with col_right:
        right_text = st.text_input(
            "Cabang 2 (untuk x ≥ a):",
            key="tab2_right_input",
            placeholder="Contoh: 2x - 1",
        )
    with col_point:
        point_val = st.number_input(
            "Titik sambung (a):",
            key="tab2_point_input",
            step=1.0,
        )

    if not left_text.strip() or not right_text.strip():
        st.info("Isi kedua cabang fungsi potongan atau pilih salah satu tombol preset di atas.")
        return

    try:
        res = analyze_piecewise_differentiability(left_text, right_text, point_val)
    except ValueError as err:
        st.error(f"**Input tidak valid:** {err}")
        return

    a_latex = sp.latex(res.point)
    a_text = str(res.point)
    f_val_text = str(res.f_at_point)
    lim_l_text = str(res.left_limit)
    lim_r_text = str(res.right_limit)
    dl_text = str(res.left_deriv_at_point)
    dr_text = str(res.right_deriv_at_point)
    cont_badge = "Kontinu" if res.is_continuous else "Putus"
    deriv_match = "Sama" if sp.simplify(res.left_deriv_at_point - res.right_deriv_at_point) == 0 else "Beda"

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="gaia-card-head">
                <div class="gaia-card-head-left">
                    {SVG_DOODLES["piecewise"]}
                    <span class="gaia-rule-pill">Titik Sambung x = {a_text}</span>
                </div>
                <span class="gaia-circle-badge">f(x)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Fungsi Potongan yang Diperiksa:**")
        st.latex(
            rf"f(x) = \begin{{cases}} "
            rf"{sp.latex(res.left_expr)}, & x < {a_latex} \\ "
            rf"{sp.latex(res.right_expr)}, & x \ge {a_latex} "
            rf"\end{{cases}}"
        )

    st.markdown(
        f"""
        <div class="gaia-bento-grid">
            <div class="gaia-bento-tile">
                <div class="gaia-bento-top">
                    {SVG_DOODLES["point"]}
                    <span class="gaia-circle-badge">f(a)</span>
                </div>
                <div class="gaia-bento-bottom">
                    <div>
                        <div class="gaia-bento-label">Nilai Titik</div>
                        <div class="gaia-bento-sub">Evaluasi x = {a_text}</div>
                    </div>
                    <div class="gaia-bento-val">{f_val_text}</div>
                </div>
            </div>
            <div class="gaia-bento-tile">
                <div class="gaia-bento-top">
                    {SVG_DOODLES["limit"]}
                    <span class="gaia-circle-badge">{cont_badge[:3]}</span>
                </div>
                <div class="gaia-bento-bottom">
                    <div>
                        <div class="gaia-bento-label">Limit Kiri / Kanan</div>
                        <div class="gaia-bento-sub">Status: {cont_badge}</div>
                    </div>
                    <div class="gaia-bento-val">{lim_l_text}<span class="gaia-bento-unit">/ {lim_r_text}</span></div>
                </div>
            </div>
            <div class="gaia-bento-tile">
                <div class="gaia-bento-top">
                    {SVG_DOODLES["slope_left"]}
                    <span class="gaia-circle-badge">f'−</span>
                </div>
                <div class="gaia-bento-bottom">
                    <div>
                        <div class="gaia-bento-label">Turunan Kiri</div>
                        <div class="gaia-bento-sub">Cabang x &lt; {a_text}</div>
                    </div>
                    <div class="gaia-bento-val">{dl_text}</div>
                </div>
            </div>
            <div class="gaia-bento-tile">
                <div class="gaia-bento-top">
                    {SVG_DOODLES["slope_right"]}
                    <span class="gaia-circle-badge">f'+</span>
                </div>
                <div class="gaia-bento-bottom">
                    <div>
                        <div class="gaia-bento-label">Turunan Kanan</div>
                        <div class="gaia-bento-sub">Kemiringan: {deriv_match}</div>
                    </div>
                    <div class="gaia-bento-val">{dr_text}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(f"#### 1. Nilai Fungsi di Titik Sambung ($x = {a_latex}$)")
        st.markdown(f"Menggunakan cabang $x \\ge {a_latex}$, yaitu $f(x) = {sp.latex(res.right_expr)}$:")
        st.latex(rf"f({a_latex}) = {sp.latex(res.f_at_point)}")

    with st.container(border=True):
        st.markdown("#### 2. Limit Kiri, Limit Kanan, dan Kekontinuan")
        st.latex(
            rf"\lim_{{x \to {a_latex}^-}} f(x) = \lim_{{x \to {a_latex}^-}} \left({sp.latex(res.left_expr)}\right) = {sp.latex(res.left_limit)}"
        )
        st.latex(
            rf"\lim_{{x \to {a_latex}^+}} f(x) = \lim_{{x \to {a_latex}^+}} \left({sp.latex(res.right_expr)}\right) = {sp.latex(res.right_limit)}"
        )
        if res.is_continuous:
            st.info(
                f"**Status Kekontinuan: Kontinu di $x = {a_latex}$** "
                f"(karena $\\lim_{{x \\to {a_latex}^-}} f(x) = \\lim_{{x \\to {a_latex}^+}} f(x) = f({a_latex}) = {sp.latex(res.f_at_point)}$)."
            )
        else:
            st.warning(
                f"**Status Kekontinuan: Tidak Kontinu di $x = {a_latex}$** "
                f"(limit kiri $= {sp.latex(res.left_limit)}$, limit kanan $= {sp.latex(res.right_limit)}$, $f({a_latex}) = {sp.latex(res.f_at_point)}$)."
            )

    with st.container(border=True):
        st.markdown(f"#### 3. Turunan Kiri ($f'_-({a_latex})$) dan Turunan Kanan ($f'_+({a_latex})$)")

        st.markdown(
            f"**Cabang kiri ($x < {a_latex}$)** — koefisien `{[str(c) for c in res.left_coeffs]}`:"
        )
        st.latex(
            r" \\ ".join(res.left_deriv_steps.term_steps_latex)
            + rf" \\ f'_-(x) = {sp.latex(res.left_deriv_steps.derivative)} \implies f'_-({a_latex}) = {sp.latex(res.left_deriv_at_point)}"
        )

        st.markdown(
            f"**Cabang kanan ($x \\ge {a_latex}$)** — koefisien `{[str(c) for c in res.right_coeffs]}`:"
        )
        st.latex(
            r" \\ ".join(res.right_deriv_steps.term_steps_latex)
            + rf" \\ f'_+(x) = {sp.latex(res.right_deriv_steps.derivative)} \implies f'_+({a_latex}) = {sp.latex(res.right_deriv_at_point)}"
        )

        if not res.is_continuous:
            st.caption(
                f"Catatan: Karena fungsi tidak kontinu di x = {a_latex}, hasil bagi beda satu sisi "
                "secara definisi limit tidak konvergen ke turunan di titik sambung."
            )

    st.markdown("#### 4. Kesimpulan Akhir")
    if res.is_differentiable:
        st.success(f"**Diferensiabel di $x = {a_latex}$**\n\n{res.reason}")
    else:
        st.error(f"**Tidak Diferensiabel di $x = {a_latex}$**\n\n{res.reason}")


def main() -> None:
    st.set_page_config(
        page_title="Kalkulator Turunan & Diferensiabilitas",
        layout="centered",
    )

    st.session_state.setdefault("tab1_expr_input", "4x^2 + 3x - 2")
    st.session_state.setdefault("tab2_left_input", "x^2")
    st.session_state.setdefault("tab2_right_input", "2x - 1")
    st.session_state.setdefault("tab2_point_input", 1.0)

    _inject_custom_css()

    curve_doodle = SVG_DOODLES["curve"]
    st.markdown(
        f"""
        <div class="gaia-topbar">
            <div class="gaia-brand">Kalkula</div>
            <div class="gaia-avatar" title="Kasus D">KD</div>
        </div>
        <div class="gaia-hero">
            <div class="gaia-eyebrow">Kasus D • Python &amp; SymPy</div>
            <h1 class="gaia-title">Kalkulator Turunan &amp; Diferensiabilitas</h1>
            <p class="gaia-subtitle">Polinomial derajat &le; 2 &amp; Uji Fungsi Potongan</p>
        </div>
        <div class="gaia-pill-banner">
            <div class="gaia-pill-left">
                {curve_doodle}
                <div class="gaia-pill-text">
                    Format cepat: <strong>4x^2 + 3x - 2</strong>, <strong>(2x + 1)(x - 3)</strong>, atau <strong>(x + 1)/(x - 2)</strong>
                </div>
            </div>
            <span class="gaia-pill-tag">x &isin; &Ropf;</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(
        [
            "Kalkulator Turunan Pertama (f'(x))",
            "Pemeriksaan Diferensiabilitas Fungsi Potongan",
        ]
    )

    with tab1:
        _render_tab_derivative()

    with tab2:
        _render_tab_piecewise()


if __name__ == "__main__":
    main()
