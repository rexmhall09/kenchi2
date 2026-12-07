"""safe_calc: arithmetic (as it was before the equation solver), sqrt, and the equation solver."""
import pytest

from search_tools import safe_calc, run_tool_calls


@pytest.mark.parametrize('expr,want', [
    ('17*23', 391), ('(12+5)/4', 4.25), ('7 + 8', 15), ('100 - 250', -150), ('10/4', 2.5), ('1/3', 0.333333), ('2/3', 0.666667),
    ('2 + 3 * 4', 14), ('(2 + 3) * 4', 20), ('-3 ** 2', -9), ('(-3) ** 2', 9), ('-5 + 3', -2), ('7 - (-3)', 10), ('+5', 5),
    ('2 ** 10', 1024), ('2^10', 1024), ('2 ** 0.5', 1.414214), ('7 // 2', 3), ('7 % 3', 1), ('1,000 + 2', 1002),
    ('5 × 3', 15), ('8 ÷ 2', 4), ('0.1 + 0.2', 0.3), ('12.5 * 4', 50), ('3.5 + 2.25', 5.75), ('1e3 + 1', 1001),
    ('0.15 * 80', 12), ('80 * (1 + 0.15)', 92), ('12 / 80 * 100', 15),
])
def test_arithmetic(expr, want):
    got = safe_calc(expr)
    assert got == want
    assert isinstance(got, int) == isinstance(want, int)       # whole results come back as ints


@pytest.mark.parametrize('expr,want', [
    ('sqrt(144)', 12), ('sqrt(2)', 1.414214), ('sqrt(0)', 0), ('sqrt(2.25)', 1.5), ('sqrt(9) + 1', 4), ('2 * sqrt(16)', 8), ('sqrt(3 + 6)', 3),
])
def test_sqrt(expr, want):
    assert safe_calc(expr) == want


@pytest.mark.parametrize('bad', ['__import__("os")', 'open("x")', '2**99999', '', 'abs(-3)', 'sqrt(-4)', 'sqrt(1, 2)', 'sqrt(x=4)', 'math.sqrt(4)',
                                 '"a" + "b"', 'True + 1', '(-8) ** 0.5', '2 ** 70', '1000001 ** 2', '10 ** 31', 'x + 1', '[1, 2]', '1 if 2 else 3', 'lambda: 1', '9' * 201])
def test_rejects(bad):
    with pytest.raises(Exception):
        safe_calc(bad)


def test_division_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        safe_calc('1 / 0')


@pytest.mark.parametrize('eq,want', [
    ('2*x + 3 = 11', 'x = 4'),
    ('2*(x-1) = 3*x+4', 'x = -6'),
    ('3*x - 7 = 2*x + 5', 'x = 12'),
    ('x/3 + 2 = 5', 'x = 9'),
    ('(2/3)*x = 8', 'x = 12'),
    ('x/2 + x/3 = 5', 'x = 6'),
    ('3*x/4 + 1 = 10', 'x = 12'),
    ('2*x = 3', 'x = 1.5'),
    ('3*x = 7', 'x = 7/3 ≈ 2.3333'),
    ('-2*x = 6', 'x = -3'),
    ('0.5*x = 3', 'x = 6'),
    ('x = 4', 'x = 4'),
    ('x + 1 = x + 2', 'no solution'),
    ('2*x + 2 = 2*(x + 1)', 'all real numbers'),
    ('x^2 - 5*x + 6 = 0', 'x = 2 or x = 3'),
    ('x**2 - 5*x + 6 = 0', 'x = 2 or x = 3'),
    ('x^2 = 49', 'x = -7 or x = 7'),
    ('x^2 + 6*x + 9 = 0', 'x = -3'),
    ('2*x^2 - 3*x - 2 = 0', 'x = -0.5 or x = 2'),
    ('x^2 - 2*x - 1 = 0', 'x ≈ -0.4142 or x ≈ 2.4142'),
    ('x^2 + 4*x - 8 = 0', 'x ≈ -5.4641 or x ≈ 1.4641'),
    ('x^2 + 1 = 0', 'no solution'),
    ('x^2 + 2*x = 15', 'x = -5 or x = 3'),
    ('x + y = 10; x - y = 2', 'x = 6, y = 4'),
    ('2*x + y = 7; x - y = 2', 'x = 3, y = 1'),
    ('x + y = 4; x - y = 0', 'x = 2, y = 2'),
    ('-x + 2*y = 3; 4*x + y = 6', 'x = 1, y = 2'),
    ('x + y = 1; 2*x + 2*y = 2', 'infinitely many solutions'),
    ('x + y = 1; x + y = 2', 'no solution'),
    ('x + y = 3; 2*x + y = 4', 'x = 1, y = 2'),
    ('x + y = 1; x - y = 1', 'x = 1, y = 0'),
    ('x + y = 5; 2*x + 2*y = 3', 'no solution'),
])
def test_equations(eq, want):
    assert safe_calc(eq) == want


@pytest.mark.parametrize('bad', ['x*y = 6', 'x^3 = 8', 'x^2 + y = 3; x = 1', 'x = y', 'sqrt(x) = 2', '2*x +', 'x == 3', 'x = 1 = 2', '1/x = 2', 'z + 1 = 3',
                                 'x*x*x = 8', '__import__("os") = 1', 'x + y + z = 1; x = 1', 'x = 1e3'])
def test_equations_rejected(bad):
    with pytest.raises(Exception):
        safe_calc(bad)


def test_run_tool_calls_uses_the_solver():
    calls = [{'id': 'c1', 'function': {'name': 'calculator', 'arguments': '{"expression": "2*x + 3 = 11"}'}},
             {'id': 'c2', 'function': {'name': 'calculator', 'arguments': '{"expression": "sqrt(144)"}'}},
             {'id': 'c3', 'function': {'name': 'calculator', 'arguments': '{"expression": "x^3 = 8"}'}}]
    out = run_tool_calls(calls, calc=True)
    assert [m['content'] for m in out] == ['x = 4', '12', 'Error: invalid expression.']
