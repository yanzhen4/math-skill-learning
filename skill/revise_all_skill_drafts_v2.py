"""Materialize Codex's per-skill static review, preserving the exact v1 snapshot.

This is a record of inspected edits, not an automated mathematical reviewer.
No provider calls, held-out questions, training data changes, or model evaluations.
"""
import copy
import hashlib
import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'output/runs/cluster-skills-quarter-v1'
OUT = BASE / 'all-skill-reviewed-v2'
ORIGINAL = OUT / 'original-v1/skills.jsonl'
rows = [json.loads(s) for s in ORIGINAL.read_text().splitlines()]
by_id = {r['group_id']: copy.deepcopy(r['skill']) for r in rows}
notes = {}


def edit(gid, reason, **fields):
    assert gid in by_id
    by_id[gid].update(fields)
    notes.setdefault(gid, []).append(reason)


def replace(gid, field, old, new, reason):
    value = by_id[gid][field]
    if isinstance(value, list):
        assert sum(old in s for s in value) == 1, (gid, old)
        value = [s.replace(old, new) for s in value]
    else:
        assert old in value, (gid, old)
        value = value.replace(old, new)
    edit(gid, reason, **{field: value})


def append(gid, field, text, reason):
    value = by_id[gid][field]
    edit(gid, reason, **{field: value + [text] if isinstance(value, list) else value + ' ' + text})


edit('C0003-G1', '区分10^k−1与10^k+1的模数条件，避免把101混入同一类例子。',
     when_to_use='Use for a positive modulus m>1 when 10^k is congruent to +1 or −1 modulo m for a convenient positive integer k. A +1 relation gives a sum of k-digit blocks; a −1 relation gives an alternating sum. Check the chosen relation explicitly before grouping digits.')
edit('C0014-G1', '原流程在零投影时会取零方向；补齐非零输入与二维退化分支。',
     when_to_use='Use to recover an orthogonal projection onto a line through the origin from v and its image p. If p≠0, p determines the line. If p=0 and v≠0 in R², the line is perpendicular to v. In higher dimensions that zero-image observation generally leaves several possible lines; v=0 provides no direction information.',
     procedure=['If p≠0, choose the nonzero direction u=p, scaled if convenient, and check (v−p)·u=0. Inconsistent data give no such orthogonal projection.',
                'If p=0 and v=(a,b)≠0 in R², take u=(−b,a). Otherwise determine whether additional data specify a unique line before proceeding.',
                'For the new vector w, compute ((w·u)/(u·u))u.', 'Check that the result is parallel to u and its residual from w is perpendicular to u.'])
edit('C0014-G2', '反射例子v+r=0时原步骤除以零；加入同像和零向量分支。',
     when_to_use='Use for orthogonal reflection across a line through the origin, given v and its image r. A nonzero v+r determines the mirror line. If r=−v≠0, a perpendicular direction determines the line in R²; higher dimensions may need more information. The zero observation v=r=0 does not determine a line.',
     procedure=['Check ‖v‖=‖r‖. If v+r≠0, take u=v+r; this also handles r=v≠0.', 'If r=−v≠0 in R², take a nonzero u perpendicular to v. In an underdetermined case, retain the possible directions instead of assigning an arbitrary line.', 'Check that ((v·u)/(u·u))u=(v+r)/2.', 'For the target w compute p=((w·u)/(u·u))u and return 2p−w.'])
append('C0019-G1', 'when_to_use', 'This component formula uses the standard oriented orthonormal coordinates in R³.', '明确叉积公式的三维标准坐标约定。')
replace('C0019-G1', 'when_to_use', 'The cross product is defined only for 3D vectors;', 'The standard three-component cross product used here is for 3D vectors;', '去掉对所有数学语境的绝对化断言。')
append('C0022-G1', 'when_to_use', 'The normal vector must be nonzero; n=(0,0) does not define a line.', '补充法向量非零。')
append('C0022-G2', 'when_to_use', 'The components must refer to the same orthonormal basis of a real Euclidean space.', '点积逐分量公式需正交归一坐标。')
replace('C0028-G1', 'procedure', 'by comparing the ratios of corresponding components', 'by finding c from a nonzero component of w and verifying v_i=cw_i for every component', '避免方向向量零分量导致比值除零。')
append('C0036-G1', 'procedure', 'This displayed algorithm is for 2×2 matrices and nonnegative integer n. Return I for n=0. If λ=0, return A for n=1 and 0 for n≥2. For larger matrices find the nilpotency index s and retain all binomial terms through B^(s−1).', '限定二阶算法，补齐λ=0和更高阶幂零情形。')
edit('C0037-G1', '单个根处相等不足以一般验证多项式余式。',
     pitfall_check='Confirm deg R<deg D and divide P−R by D to check that the remainder is zero. Alternatively check equality at every distinct root of D, including derivative conditions for multiplicities. Checking one root alone is only a partial check unless an additional minimal-polynomial argument justifies it.')
append('C0050-G1', 'pitfall_check', 'The displayed a,b give a valid representation. If M=λI with λ≠0, all pairs satisfying aλ+b=1/λ work; uniqueness requires M not to be a scalar matrix.', '补充标量矩阵下系数不唯一。')
append('C0052-G1', 'procedure', 'In Rⁿ use the single equation Σu_i v_i=0 to describe the (n−1)-dimensional subspace. The slope formula is only for R², and only when b≠0.', '适用范围写Rⁿ但流程只有二维；补上通用形式。')
edit('C0053-G1', '正有理指数不能按字面拆成非整数份；补充正系数并改为加权AM-GM。',
     when_to_use='Use for x_i>0, c_i>0, k_i>0 and S>0 with Σc_i x_i=S, to maximize Πx_i^k_i. Extra constraints must permit the equality point.',
     procedure=['Set N=Σk_i and weights w_i=k_i/N.', 'Apply weighted AM-GM to y_i=c_i x_i/k_i: Σw_i y_i=S/N ≥ Πy_i^w_i.', 'Raise to N and rearrange to obtain Πx_i^k_i ≤ (S/N)^N Π(k_i/c_i)^k_i.', 'Equality holds at x_i=k_i S/(Nc_i). Verify these values satisfy all constraints.'])
replace('C0054-G1', 'procedure', 'Equality holds when wᵢxᵢ/cᵢ is the same for all i, so xᵢ = λcᵢ/wᵢ.', 'If at least one cᵢ is nonzero, equality holds at xᵢ=λcᵢ/wᵢ, including xᵢ=0 where cᵢ=0.', '消除cᵢ=0时的除零。')
append('C0054-G1', 'procedure', 'If all c_i=0, the constraint is feasible only for s=0; then the minimum is 0 at all x_i=0.', '补充约束向量全零。')
replace('C0058-G1', 'when_to_use', '所有指数同号，这时只有取不到的下确界 0', '所有非零指数同号时，可变部分只有取不到的下确界0；若还有零指数项，原式的下确界要加上这些常数项', '零指数常数项会改变下确界。')
replace('C0062-G1', 'when_to_use', 'If the line does not pass through the origin, project only onto its direction vector.', 'For an affine line P+t d, the nearest point to X is P+proj_d(X−P); a projection onto the direction alone is a different requested quantity.', '区分仿射直线上的最近点和方向投影。')
replace('C0064-G2', 'when_to_use', 'It also does not apply to variable exponents unless you reduce them with Euler or Fermat.', 'If an exponent is unknown, extra information is needed; exponent reduction by Euler or Fermat requires the relevant coprimality assumptions.', '去掉无条件建议指数定理。')
append('C0066-G2', 'procedure', 'For bx−c, synthetic division at c/b returns the quotient for x−c/b. Divide that quotient by b to get the quotient for bx−c; the remainder is unchanged.', '补充非首一线性除式商的缩放。')
append('C0068-G1', 'procedure', 'Before searching for a power congruent to ±1, check gcd(p_i,m)=1. For a non-coprime factor, use repeated squaring directly modulo m or split m into coprime prime powers and use CRT.', '非互素底数不保证存在±1周期，原算法会卡住。')
replace('C0070-G1', 'procedure', 'Split the terms into equal pieces so the variable cancels in their product: write a·x^m as k equal pieces (a/k)·x^m and c·x^(−k) as m equal pieces (c/m)·x^(−k).', 'For integer m,k, split a·x^m into k pieces and c·x^(−k) into m pieces. For arbitrary positive m,k, use weighted AM-GM with weights k/(m+k), m/(m+k) on a·x^m divided by the first weight and c·x^(−k) divided by the second.', '非整数指数需用加权形式。')
replace('C0070-G1', 'procedure', 'Apply AM-GM to the N = k + m pieces: their sum is at least N times the N-th root of their product.', 'The common bound is (m+k)(a/k)^(k/(m+k))(c/m)^(m/(m+k)).', '给出两分支一致且可执行的界。')
append('C0075-G1', 'procedure', 'For unmatched factors use sin A cos B=[sin(A+B)+sin(A−B)]/2, and sin A sin B=[cos(A−B)−cos(A+B)]/2.', '补上适用条件声称支持的一般积化和差公式。')
replace('C0077-G1', 'when_to_use', '按常规约定，垂直只要求方向向量正交，异面直线也算垂直。', '求方向夹角90°时只需方向向量正交；“垂直直线”是否还要求相交，按题目定义处理。', '空间垂直术语依教材定义，避免写死。')
replace('C0077-G1', 'procedure', '仅当题目明确要求两直线相交时才做这一步', '当题目要求相交或其垂直定义包含相交时做这一步', '与修订的垂直定义一致。')
replace('C0077-G1', 'pitfall_check', '题目没有要求相交时，不要加上相交条件', '题目采用仅方向正交的定义时，不要加上相交条件', '统一流程与检查条件。')
replace('C0083-G1', 'procedure', 'If it equals -k, rewrite the expression with the opposite sign first.', 'In general set t=tan(A+B); the expression becomes t+(k−t)tan A tan B. It is the constant k only when t=k.', '原稿建议任意改符号会改变表达式。')
append('C0083-G1', 'when_to_use', 'Both tan A and tan B must also be defined.', '补齐单角正切定义域。')
replace('C0086-G2', 'procedure', 'Reduce the equation to a linear form αv = w and solve v = w/α, provided α ≠ 0.', 'Write v in components and solve the resulting linear system Lv=w. If it reduces to αv=w with α≠0, divide by α; otherwise use the system rank to identify no solution, one solution, or a family.', '一般三重积方程未必化为标量乘向量。')
append('C0097-G1', 'when_to_use', 'If a negative exponent occurs, its base must be nonzero; treat x^0 at x=0 according to the original expression.', '补充负指数定义域。')
edit('C0129-G1', '整除一步终止时没有“非零余数”，应返回最后非零除数。', procedure=['Start with a≥b>0.', 'While b≠0, compute r=a mod b and replace (a,b) by (b,r).', 'Return the final a. It is the last nonzero divisor, including the case where the first remainder is zero.'])
replace('C0165-G1', 'procedure', 'Confirm that equality is reachable with Au/p = Bv/q while satisfying the constraint.', 'Require S≥0. For (p,q)≠(0,0), use (u,v)=λ(p/A,q/B) with λ²(p²/A+q²/B)=S. If p=q=0, the objective is identically zero on the feasible ellipse. This avoids dividing by a zero p or q.', '补齐零系数与椭圆可行性。')
edit('C0180-G1', '原文把公差与相邻差混用，导致递增序列的符号错误；奇数项需分离。',
     procedure=['Write a_i=a_1+(i−1)d, where d=a_(i+1)−a_i.', 'Pair a_(2j−1)²−a_(2j)²=−d(a_(2j−1)+a_(2j)).', 'If there are 2m paired terms, sum their bases as m(a_1+a_(2m)) and multiply by −d.', 'If a final positive term a_(2m+1)² remains, add it separately. If the original signs start negative, adjust all signs consistently.'])
edit('C0218-G1', '加权倒数在负权或零权时等号条件不同，明确正权。',
     when_to_use='Use for x_i>0 with Σx_i=S>0, to minimize Σ1/x_i. For the weighted extension Σw_i²/x_i below, assume every w_i>0. Extra bounds or integer requirements must allow the equality point.')
append('C0242-G1', 'procedure', 'If the final coefficient of x is zero, a zero constant gives every domain-allowed x, and a nonzero constant gives no solution.', '线性退化时不能除以零。')
replace('C0247-G1', 'procedure', 'sinθ−cosθ 的符号（即象限）', 'sinθ−cosθ 的符号（结合具体角度范围，单凭象限未必够）', '同一象限内sin−cos也可能变号。')
edit('C0253-G1', '存在非循环前缀时原稿漏乘10^m，重写消元公式。',
     procedure=['Let m be the number of nonrepeating decimal digits and n the repeating-block length.', 'For a nonnegative decimal x, write A=floor(10^(m+n)x) and B=floor(10^m x) from its digits.', 'The repeating tails cancel: (10^(m+n)−10^m)x=A−B.', 'Thus x=(A−B)/(10^m(10^n−1)). Reduce the fraction. For a negative decimal, apply the construction to its magnitude and restore the sign.'])
replace('C0263-G1', 'procedure', 'for example 3s² + 4s − 4 = 0 when the expression is required to equal s', 'using the coefficients and target specified in the current problem', '去掉来源题专用方程，保留可迁移变换。')
append('C0276-G1', 'procedure', 'Before multiplying, check that the conjugate is nonzero. If it is zero while the original denominator is nonzero, simplify the equal-radical expression directly to a single radical term.', '原分母非零不保证共轭非零，例如相等正根之和。')
edit('C0305-G1', '原步骤只覆盖一个短周期内的负指数，任意求和上限可能仍得到负指数。',
     name='Sum negative powers using a modular inverse and its cycle',
     procedure=['Assume m>1 and gcd(a,m)=1. Find b=a^(-1) mod m by extended Euclid.', 'Replace each a^(−k) with b^k mod m.', 'For consecutive k, find a period d with b^d≡1. Split the sum into full blocks of length d and a remainder, accounting for its starting exponent.', 'Sum residues directly or use the integer geometric-series identity before reducing modulo m. Modular division by b−1 is allowed only when gcd(b−1,m)=1.', 'Reduce the total into 0,…,m−1.'])
replace('C0307-G1', 'when_to_use', 'The circle is real only if r² > 0.', 'A nondegenerate circle requires r²>0. If r²=0 the locus is a point; if r²<0 it is empty.', '补充退化圆分类。')
append('C0339-G1', 'procedure', 'If both columns change simultaneously, write the new matrix as M T and use det(MT)=det(M)det(T). Replacing both independently by their self-coefficients is generally wrong.', '多列同时线性组合不能独立套单列规则。')
replace('C0356-G1', 'procedure', '√(p²/q²) = p/q', '√(p²/q²) = |p/q|', '偶次根必须保留绝对值。')
edit('C0362-G1', '提取平方因子后遗漏分母系数k，原后续约分步骤改变值。',
     procedure=['Write n=k²m with k>0 and m squarefree, so a/(b√n)=a/(bk√m).', 'Multiply by √m/√m to obtain a√m/(bkm).', 'Cancel common rational factors and normalize the denominator sign.', 'Verify by multiplying the result by the original denominator b√n.'],
     pitfall_check='Retain the extracted coefficient k in the denominator. Check equality with the original expression, a rational denominator, and a squarefree remaining radicand.')
edit('C0364-G1', '按实际变量指数匹配，覆盖常数项、x²等单项式底数。',
     when_to_use='Use to extract a coefficient from a sum of binomial powers (A+B)^n, where A and B are monomials, including constants, and n is a nonnegative integer. Track the exponent of every variable in the target monomial.',
     procedure=['For each binomial write its general term C(n,j)A^(n−j)B^j, 0≤j≤n.', 'If A=α∏x_i^a_i and B=β∏x_i^b_i, its exponent of x_i is (n−j)a_i+jb_i.', 'Solve all exponent-matching equations for integer j in [0,n]. If none works this binomial contributes zero.', 'For every valid j add C(n,j)α^(n−j)β^j, including any outer scalar; then sum over the binomial powers.'],
     pitfall_check='Match exponents of the actual monomials, not just j to the requested power. If A and B have the same exponent vector, multiple j values may contribute and must all be summed.')
append('C0412-G1', 'procedure', 'For a ceiling use the least integer at least t, equivalently ceil(t)=−floor(−t).', '补上适用范围中的ceil步骤。')
edit('C0437-G1', '原检查要求周期差，忽略使用对称恒等式后差可能非周期。',
     pitfall_check='Check the target interval, the function domain, and equality of the original and reduced trig values. A pure periodic shift has θ−n an integer multiple of T; a symmetry transformation need not. Tangent is undefined at 90°+180°k, so those inputs have no finite principal tangent value.')
append('C0447-G1', 'when_to_use', 'The displayed azimuth formulas require x²+y²>0. On the z-axis the azimuth is unspecified; determine whether the transformed point is independent of that choice, or follow an explicit convention.', '补齐球坐标极轴分母为零。')
edit('C0471-G1', '补上反向求低次幂和时的正负分支与实数约束。',
     name='Reciprocal power sums by recurrence and reversible squaring',
     when_to_use='Use for S_m=x^m+x^(−m), x≠0, to move between related integer powers. Track whether x is real or complex and any sign restrictions.',
     procedure=['Use S_(2m)=S_m²−2 and S_(3m)=S_m³−3S_m.', 'More generally set S_0=2 and use S_((k+1)m)=S_m S_(km)−S_((k−1)m).', 'To reverse doubling, S_m=±√(S_(2m)+2). Select signs from the original domain.', 'For real nonzero x and even m, S_m≥2, so take the nonnegative branch. For odd m its sign is the sign of x, and |S_m|≥2. Keep both possibilities if neither is determined.', 'Substitute back into the given relation and target.'])
edit('C0494-G2', '空箱导致对称群作用非自由，直接除以k!不能作为一般核验。',
     pitfall_check='Divide by factorials of repeated nonempty block sizes exactly once. Verify independently using S(n,j)=jS(n−1,j)+S(n−1,j−1), with S(0,0)=1, and sum over j≤min(n,k). Include j=0 for n=0.')
replace('C0499-G1', 'when_to_use', 'The value is undefined when the underlying sin, cos, or tan is 0.', 'csc and cot require sin θ≠0; sec requires cos θ≠0. In particular cot is 0 when cos θ=0 and sin θ≠0, even though tan is undefined there.', '修正cot在正切无定义点的判断。')
replace('C0521-G2', 'pitfall_check', 'a² − b² > 0', 'a² − b² ≥ 0; equality is the circle case with coincident foci', '圆作为椭圆边界不能排除。')
edit('C0570-G1', '记录约分前的全部排除点，并允许不可约因子的符号分析。',
     procedure=['Record every real zero of every original denominator as an excluded point.', 'Move all terms to one side, then combine and factor the rational function. Cancel only while keeping the original excluded set.', 'Find all real numerator and denominator zeros. Retain irreducible factors and determine their signs rather than forcing a linear factorization.', 'Build a sign chart using these critical points plus the original holes. Test an interior point of each interval or use factor multiplicities.', 'Select intervals with the required sign. Include a numerator zero only for a non-strict inequality and only if it belongs to the original domain.', 'Remove every original excluded point and check the resulting intervals in the original inequality.'])
edit('C0604-G1', '坐标可为有理或实数，不能无条件求gcd；A=0时不能强制A>0。',
     procedure=['Form u=B−A and v=C−A, then n=u×v.', 'If n=0, the points do not determine a unique plane. Otherwise write n·(X−A)=0.', 'Compute D=−n·A to get n_x x+n_y y+n_z z+D=0.', 'For rational coefficients, clear all denominators, then divide all four integer coefficients by their gcd.', 'Use the requested sign convention when possible. If the first coefficient is zero, use the first nonzero coefficient to normalize unless the problem specifies otherwise.'])
append('C0628-G1', 'procedure', 'Before assigning a conic type, check for degeneracy and enforce the parameter range. The discriminant alone does not distinguish an empty set, a point, or a pair of lines from a nondegenerate conic.', '判别式只给类型候选，还需非退化和参数域。')
append('C0629-G1', 'procedure', 'The general linear inversion requires ad−bc≠0. If it vanishes, determine the line relation directly and retain the range of the real parameter t≠0. Also distinguish xy=0 (two lines) from xy=K with K≠0 (a hyperbola).', '补上奇异系数与退化双曲线。')
edit('C0731-G1', '原稿凭平方项符号无条件分类，漏xy项和退化曲线。',
     procedure=['Record the original restrictions on r, θ and every denominator.', 'Use x=r cosθ, y=r sinθ, r²=x²+y² and appropriate angle identities to eliminate r,θ.', 'For a quadratic write Ax²+Bxy+Cy²+Dx+Ey+F=0. If B≠0 rotate axes or use the quadratic-form eigenvalues.', 'Complete squares and check feasibility and degeneracy. For a nondegenerate real conic, B²−4AC<0 gives ellipse type, =0 parabola type, >0 hyperbola type; a circle requires equal quadratic eigenvalues.', 'Handle a resulting linear equation as a line, and separately classify points, empty sets, or pairs of lines. Restore any restrictions introduced by denominator clearing, squaring, or multiplication by r.'])
edit('C0731-G2', '偏心率须非负；m=0、零分子和平方新增点须处理，移项符号原稿含混。',
     when_to_use='Use for r=k/(m+n cosθ) or r=k/(m+n sinθ), with m≠0 and k≠0, after normalization to r=p/(1+q cosθ) or its sine version. In the standard nonnegative-radius focus/directrix convention require p>0 and take e=|q|.',
     procedure=['Normalize p=k/m and q=n/m. Check the radius convention and denominator restrictions.', 'Classify the nondegenerate conic by e=|q|: e=0 circle, 0<e<1 ellipse, e=1 parabola, e>1 hyperbola.', 'For the cosine form multiply to obtain r+q x=p, hence r=p−q x. For the sine form use r=p−q y.', 'Square to get x²+y²=(p−q x)² or (p−q y)², then complete squares.', 'Restore the unsquared sign and original polar-domain restrictions when describing the actual trace.'])
append('C0745-G1', 'procedure', 'If the resolvent has no positive rational root, solve its cubic for an admissible positive real u rather than assuming rationality. If summing distinct roots, count a double quadratic root only once; otherwise follow the stated multiplicity convention.', '有理根试探未必成功，重根求和需约定。')
append('C0758-G1', 'procedure', 'If categories overlap and the first event does not specify whether the drawn item is in the second category, split the first draw into intersection and nonintersection cases, compute conditional counts in each, then add. One fixed favorable count is insufficient.', '交叠类别下第二次抽取数量依赖第一步分支。')
append('C0775-G1', 'procedure', 'If no positive root remains, report that the specified model has no later ground-contact time. This occurs, for example, when c=0 and b≤0.', '补齐从地面向下或静止的边界。')
append('C0799-G1', 'when_to_use', 'Require n≠0.', '平面法向量必须非零。')
append('C0799-G2', 'when_to_use', 'Require n≠0; two spanning vectors must be linearly independent.', '补齐非零法向与张成向量独立条件。')
edit('C0803-G1', '变量可为负且偶数次幂仍可开根，提取时必须绝对值。',
     when_to_use='Use for products of real square roots whose individual radicands are nonnegative. Variable signs must be tracked from the problem; nonnegative radicands do not force every variable to be nonnegative.',
     procedure=['Combine √A√B=√(AB) only after checking A≥0 and B≥0.', 'Factor the combined radicand into square factors times a remaining nonnegative part.', 'Extract √(u²)=|u|. For a variable power, √(x^(2k))=|x^k|.', 'Remove absolute values only when the original assumptions justify the sign.', 'Check that the result is nonnegative and its square equals the original product of radicands.'])
edit('C0828-G1', '原流程依赖来源图中特定共享顶点，改为通用两直线参数联立。',
     procedure=['Express each side point as an affine combination. Internal division XE:EY=m:n gives E=(nX+mY)/(m+n). For external division use signed coefficients and verify placement.', 'Write the two lines as P=U+t(V−U) and P=W+s(Z−W).', 'Equate the coefficients in an affine basis of the nondegenerate triangle and solve the resulting two linear equations for t,s.', 'If the system is singular, identify parallel or coincident lines rather than forcing a unique intersection.', 'Substitute back to express P=xA+yB+zC with x+y+z=1.'])
edit('C1009-G1', '原步骤在A或C为零时直接除零，重排各分支。',
     procedure=['If A=C=0, solve the remaining linear equation. If all coefficients vanish the locus is the whole plane; a nonzero constant alone gives the empty set.', 'For each nonzero quadratic coefficient complete its square. Keep any other variable linear; never divide by a zero A or C.', 'If A,C are both nonzero, write A(x−h)²+C(y−k)²=K. Same-sign A,C give an ellipse/circle when K has that sign, a point for K=0, and an empty set otherwise.', 'Opposite-sign A,C give a hyperbola for K≠0 and two intersecting lines for K=0.', 'With exactly one quadratic coefficient nonzero, a nonzero linear coefficient of the other variable gives a parabola. Otherwise solve the single-variable quadratic: two, one, or no distinct real roots give two parallel lines, one line, or the empty set.'])
append('C1022-G1', 'procedure', 'If the reduced equation is identically zero, the whole axis belongs to the curve; if it is a nonzero constant equal to zero, there are no intercepts. A repeated root gives one distinct intercept, but calling it tangency also requires the usual nondegenerate smooth-curve conditions.', '补充恒等式与退化交点，避免无条件判切线。')
replace('C1093-G1', 'procedure', 'Narrow down the candidates by checking for sign changes: if g(m) and g(n) have opposite signs, a root lies between m and n.', 'Use sign changes to prioritize intervals containing a root, but keep testing all rational candidates as needed: even-multiplicity roots need not change sign.', '符号不变不能排除偶重根。')
replace('C1150-G1', 'procedure', 'Factor the numerator, for example c² + 6c − 27 = (c − 3)(c + 9).', 'Factor the numerator or divide it by c−r to verify the proposed common factor.', '去掉来源题特定数值多项式。')
append('C1188-G1', 'when_to_use', 'The ratio test presumes a nonzero first term; an explicitly all-zero series has sum 0.', '零首项不能作比，零级数需单独处理。')
edit('C1223-G1', '原流程用特定图中CHX/CZB并把目标普遍归为某顶角，改成明确可迁移角关系。',
     when_to_use='Use in a nondegenerate acute triangle ABC with orthocenter H, to find angles involving altitude rays and sides. For right or obtuse triangles, determine ray directions and supplementary angles separately.',
     procedure=['Mark AH⊥BC, BH⊥CA and CH⊥AB, adding altitude feet if useful.', 'For angles between altitudes in an acute triangle use ∠AHB=180°−∠C, ∠BHC=180°−∠A, and ∠CHA=180°−∠B.', 'For a side and altitude at a vertex use right-triangle complements. For example ∠HAB=90°−∠B and ∠HAC=90°−∠C.', 'Identify the exact rays of the requested angle. Reversing a ray replaces an angle by its supplement, so distinguish a foot beyond H from a vertex ray.', 'Use the triangle angle sum to recover a missing vertex angle, then verify the target using the marked perpendiculars.'],
     pitfall_check='A target between two altitude rays usually uses a supplement; a side-altitude angle uses a complement. Track endpoints and ray directions rather than copying diagram letters. Check every right triangle used and the positivity of angles for the acute case.')
edit('arithmetic_progression_count', '补齐步长方向、空序列和严格端点。',
     procedure=['Take the progression a+jd for integers j≥0 and d≠0.', 'For an inclusive bound L in the direction of travel, compute q=(L−a)/d. If q<0, there are no included terms.', 'Otherwise the number is floor(q)+1. If L is an actual final term, q must be a nonnegative integer.', 'For a strict terminal bound exclude the endpoint when q is an integer. Translate any additional lower or upper bounds into inequalities on j first.'])
edit('complete_square', 'x+h同样适用配方，区别只是读参数符号。',
     when_to_use='Use for a quadratic ax²+bx+c with a≠0, to find vertex form, axis, or extremum. The same completed square supports either a(x−h)²+k or a(x+p)²+k notation; match signs to the requested convention.')
edit('evaluate_defined_function', '泛化为按定义代入并由内向外执行，覆盖自定义有理运算与定义域。',
     name='Evaluate explicit functions and custom operations by substitution',
     when_to_use='Use when explicit formulas define a function or an operation such as F(u,v) or u⋆v, and numerical or nested inputs are supplied. Every intermediate result must lie in the next formula’s domain.',
     procedure=['Copy the defining formula and identify which argument replaces each variable; preserve argument order.', 'Start at the innermost operation and substitute its inputs with parentheses around signed values.', 'Check all domain restrictions, including nonzero denominators, nonnegative real square-root arguments, and positive log arguments.', 'Evaluate that operation exactly, substitute the value into the next outer operation, and repeat.', 'Check the final result by re-evaluating the original nesting. Use algebraic identities only when they preserve the original domain.'],
     pitfall_check='A custom operation may be noncommutative and nonassociative. Preserve parentheses and argument order. An undefined inner operation makes the full nested expression undefined.')
append('extract_square_factor', 'procedure', 'For a negative integer radicand with odd root index, factor its absolute value and restore the negative sign. An even root of a negative radicand has no real value.', '负整数不能直接质因数分解，奇数根先取绝对值。')
append('modular_inverse', 'when_to_use', 'Assume integer m>1 and integer a. Reduce a modulo m first, so the trial-division shortcut uses a nonzero representative.', '排除模1和a=0导致的快捷步骤除零。')
edit('multiset_permutations', '除以1!合法且无影响，原提醒易误导。',
     pitfall_check='Count every repeated item, including separated occurrences. Verify Σk_i=n and include one factorial per distinct item type; factors 1! may be retained or omitted since they equal 1.')
replace('parabola_standard_form', 'procedure', 'The focal distance is p = 1/(4a).', 'The signed focal parameter is p=1/(4a), and the geometric focal distance is |p|.', '区分带符号参数与非负距离。')
append('quadratic_vertex', 'when_to_use', 'Require a≠0. For open endpoints use limiting values and decide whether the extremum is attained.', '补齐非二次及开区间极值。')
append('reciprocal_sum_cauchy', 'procedure', 'The weighted equality formula above assumes a>0 and b>0. If a weight is zero and all variables must remain strictly positive, analyze the boundary limit and attainment separately.', '加权倒数的零系数可能仅有下确界。')
append('special_angle_trigonometry', 'procedure', 'At 0°,90°,180°,270° use the unit-circle coordinates directly. Compute tan=sin/cos and sec=1/cos only if cos≠0, and cot=cos/sin and csc=1/sin only if sin≠0.', '原步骤未处理坐标轴与三角函数无定义。')
replace('spherical_to_cartesian', 'pitfall_check', 'z < 0 exactly when φ > π/2, and the point (x, y) must lie in the quadrant that θ indicates.', 'For ρ>0, z<0 exactly when φ>π/2. An azimuth quadrant check applies when ρ sinφ>0; at the origin or poles the planar coordinates vanish.', '原点和极点例外。')
edit('vector_projection', '未知方向使方程可能是二次；不能声称一定线性。',
     procedure=['Write proj_v u=((u·v)/(v·v))v, retaining v≠0.', 'If the prescribed projection is p, require p to be parallel to v and require (u−p)·v=0. These two conditions together are sufficient.', 'If p=c v with a known coefficient, use u·v=c(v·v).', 'Solve the resulting equations under the original restrictions. They are linear when only u is unknown and v is fixed, but may be nonlinear when v is unknown.', 'Reject v=0 and verify every surviving solution in the full original projection equation.'])

edit('C0136-G1', '正x前提与后文负根提醒冲突，先求原式定义域再做绝对值变换。',
     when_to_use='Use when logarithm bases are positive powers of one common base b>0, b≠1, and the arguments are powers of a real unknown. First determine the domain from every original argument and base.',
     procedure=['Record positivity of each original argument and valid bases. If an odd integer power of x occurs as an argument, it requires x>0; even powers may allow x<0.', 'For x>0 use log_(b^k)(x^m)=(m/k)log_b x with k≠0. If x may be negative and m is even, use (m/k)log_b|x| instead.', 'Collect terms into C log_b u=R, where u=x or |x| as justified.', 'If C≠0 obtain u=b^(R/C), then recover the domain-allowed signs of x. If C=0, distinguish an identity from an inconsistent equation.', 'Substitute every candidate into the original logs and check domains and equality.'])
append('C0262-G1', 'pitfall_check', '在实数范围拆分 log(xy) 或 log(x/y) 前，必须分别确认 x>0、y>0；乘积为正但两个因子均负时，先算乘积，不能拆成两个实对数。', '明确对数拆分中各因子为正的条件。')
append('C0484-G1', 'procedure', 'For the recurrence set p(0,k)=1 for k≥0, p(n,0)=0 for n>0, and p(n,k)=0 for n<0. For exactly k nonempty boxes count p(n−k,k).', '补齐分拆递推初值及非空箱计数。')
replace('C0641-G1', 'procedure', '恰好有一段成立时就选定这一段。', '恰好有一段成立时选定这一段；多段成立时，检查这些表达式在该输入是否给出相同值，相同则仍有唯一函数值，不同则定义有矛盾。', '一致的重叠分段仍能定义函数。')
replace('C0641-G1', 'pitfall_check', '确认恰好只有一个为真', '确认至少有一个为真，且所有为真的分支给出同一个值', '核验与重叠分支规则一致。')
append('C0683-G1', 'pitfall_check', 'Track domains through the unreduced compositions, before cancellations. Check the first min(n,k) actual applications for a period k and requested iterate n; algebraic periodicity alone does not restore points excluded during an earlier application.', '周期缩短次数可能漏掉中途出现的极点。')
replace('C0687-G1', 'procedure', 'Count the terms: n=M−m+1.', 'If m>M the sum is 0. Otherwise count n=M−m+1 terms.', '空区间不能使用负项数求和。')
replace('C0719-G1', 'when_to_use', 'For values that are not standard, this method does not give an exact answer.', 'If a value is not in the standard table, try angle identities or retain arccos(a) as an exact form.', '未命中标准表仍可能有精确值。')
edit('C0996-G1', '双曲线标准化前右侧可负，正数要求不能通用。',
     pitfall_check='Classify after simplifying all coefficients. Use completed-square form and the quadratic-form signs together to check whether a real nondegenerate curve exists; a negative right-hand side is not by itself a degeneracy test. If all quadratic terms cancel, solve the remaining linear or constant equation.')
replace('C1022-G1', 'procedure', 'there is 1 (the curve is tangent to the axis)', 'there is 1 distinct real intercept', '去掉适用于退化曲线时不成立的切线断言。')
append('C1132-G1', 'pitfall_check', 'The factorial sequence starts with 0!=1!=1, so distinct smallest indices can give the same factorial value.', '说明0!和1!的边界。')
replace('C0185-G1', 'pitfall_check', 'confirm that the number of distinct exponents is right', 'confirm each coefficient sum, allowing an exponent to disappear when its coefficient cancels to zero', '消项后不同指数个数会减少。')
edit('C0276-G2', '保留适用式k/(m√n)中的完整系数m·s。',
     procedure=['Write n=s²r with s>0 and r squarefree, so k/(m√n)=k/(ms√r), m≠0.', 'Multiply by √r/√r to obtain k√r/(msr).', 'Cancel common factors between the rational numerator coefficient and the full denominator msr, then normalize the denominator sign.'])


def main():
    now = datetime.now(timezone.utc).isoformat()
    assert len(rows) == len(by_id) == 258
    assert ORIGINAL.read_bytes() == (BASE/'all-skill-drafts-v1/skills.jsonl').read_bytes()
    reviewed, audit = [], []
    for original in rows:
        gid = original['group_id']
        skill = by_id[gid]
        assert set(skill) == {'name','when_to_use','procedure','pitfall_check'}
        assert all(isinstance(skill[k], str) and skill[k].strip() for k in ('name','when_to_use','pitfall_check'))
        assert isinstance(skill['procedure'], list) and all(isinstance(v,str) and v.strip() for v in skill['procedure'])
        changed = original['skill'] != skill
        assert changed == (gid in notes), gid
        record = copy.deepcopy(original)
        record.update(skill=skill, previous_status=original['status'],
                      status='static_review_revised' if changed else 'static_review_retained',
                      static_review={'reviewer':'Codex', 'reviewed_at':now,
                                     'scope':'all four fields; mathematical identities, assumptions, branches, executable steps, source-specific wording',
                                     'new_model_cross_validation':False})
        reviewed.append(record)
        audit.append(dict(group_id=gid, side=original['side'], source_id=original['source_id'],
                          decision='revised' if changed else 'retained',
                          reasons=notes.get(gid, ['逐条静态检查四个字段，未发现本轮需要修改的明显数学或流程问题。']),
                          original_skill=original['skill'], revised_skill=skill))
    OUT.mkdir(exist_ok=True)
    for name, records in [('skills.jsonl',reviewed), ('review_records.jsonl',audit)]:
        (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    summary=dict(reviewed_at=now, reviewer='Codex direct static review', total=len(rows),
                 original_snapshot=str(ORIGINAL.relative_to(ROOT)),
                 counts=dict(Counter(r['decision'] for r in audit)),
                 by_side={s:dict(Counter(r['decision'] for r in audit if r['side']==s)) for s in ('training','evaluation')},
                 original_sha256=digest(ORIGINAL), revised_sha256=digest(OUT/'skills.jsonl'),
                 scope='Full static review of 258 skill texts. Edits address explicit mathematical errors, missing conditions/branches, procedural gaps and source-specific wording.',
                 heldout_questions_used=False, fresh_cross_problem_model_evaluation=False,
                 prior_review_status_preserved=True,
                 provenance='Original skills generated by Opus; this revision inspected and edited directly by Codex. Original reference-solution provenance is unchanged.')
    (OUT/'review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Skill 全量静态审核 v2</title>',
           '<style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px;text-align:left}pre{white-space:pre-wrap;word-break:break-word;font:14px/1.6 system-ui}details{margin:20px 0;border:1px solid #ddd;padding:12px}</style>',
           f'<h1>Skill 全量静态审核 v2</h1><p>共检查 {len(rows)} 条，修订 {len(notes)} 条，保留 {len(rows)-len(notes)} 条。原版和修订版均完整保存。</p>',
           '<p>本轮逐条核对数学公式、适用条件、边界分支和步骤。跨题模型验证沿用已有记录，本轮未新增模型运行。最终保留测试题未参与此次修改。</p>',
           '<table><tr><th>聚类</th><th>侧别</th><th>决定</th><th>修改原因</th></tr>']
    for a in audit:
        parts.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in [a['group_id'],a['side'],a['decision'],'；'.join(a['reasons'])])+'</tr>')
    parts.append('</table><h2>逐条原版与修订版</h2>')
    for a in audit:
        parts.append('<details><summary>'+html.escape(a['group_id']+' — '+a['decision'])+'</summary><h3>原版</h3><pre>'+html.escape(json.dumps(a['original_skill'],ensure_ascii=False,indent=2))+'</pre><h3>修订版</h3><pre>'+html.escape(json.dumps(a['revised_skill'],ensure_ascii=False,indent=2))+'</pre></details>')
    parts.append('</html>')
    (OUT/'review.html').write_text('\n'.join(parts))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
