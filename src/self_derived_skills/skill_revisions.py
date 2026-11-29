"""Human-written diagnostic skill revisions based on source-pilot errors.

These prompts are evaluated on their source problems, not a held-out benchmark.
They contain general procedures without source-problem values or final answers.
"""

REVISED_SOURCE_SKILLS = {
    "d712056b2422e573": (
        "For a missing coordinate with known slope m, use y_2 - y_1 = m(x_2 - x_1), "
        "keeping the same point order in both differences; isolate the unknown coordinate, "
        "check it in this equation once, and report the result directly."
    ),
    "8e2a1d739da189b1": (
        "In a number word problem, let x be the original number: 'a is subtracted from it' "
        "means x - a, and 'divided by b' means x/b; form each expression independently "
        "from x, equate them, solve, and verify both using the original number."
    ),
    "0e65c74843509502": (
        "To compute an LCM, factor each number, take the union of all primes appearing "
        "in either factorization, and multiply each prime raised to the larger of its "
        "two exponents; verify that the result is divisible by both original numbers."
    ),
    "6d535233479763fd": (
        "For (u + vi) - k(s + ti), distribute the entire coefficient -k to both terms "
        "inside the second parentheses, then combine real and imaginary coefficients "
        "separately: (u - ks) + (v - kt)i."
    ),
    "c3d9d7fd8787608f": (
        "Convert a base-b numeral to decimal by reading its digits left to right: start "
        "with the first digit, then repeatedly multiply the running total by b and add "
        "the next digit; after the last digit, report that total directly."
    ),
    "8292fc112f8250dd": (
        "For a regular polygon with each interior angle alpha degrees, the exterior "
        "angle is 180 - alpha degrees; the exterior angles sum to 360 degrees, so "
        "the number of sides is n = 360/(180 - alpha)."
    ),
    "3880f4f947fe68ea": (
        "The two legs of a right triangle are perpendicular, so they are the base and "
        "height: area = (leg_1 * leg_2)/2; perform that multiplication and division, "
        "then report the result in square units directly."
    ),
}
