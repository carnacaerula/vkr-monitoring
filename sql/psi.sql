-- Расчет PSI на стороне базы данных (формула 3 ВКР).
-- Границы интервалов и базовые доли берутся из mon_reference, текущие доли
-- считаются функцией width_bucket. Как и в Python-реализации:
--   * пропуски образуют отдельный последний интервал;
--   * нулевые доли заменяются на 0,0001, после чего доли нормируются.
--
-- Пример вызова:
--   SELECT psi_sql(1, DATE '2025-07-31');

CREATE OR REPLACE FUNCTION psi_sql(p_reference_id integer, p_date date)
RETURNS double precision
LANGUAGE sql STABLE AS $$
WITH ref AS (
    SELECT product, feature, slice_type, bin_edges, base_shares,
           array_length(base_shares, 1) AS n_bins          -- интервалы + интервал пропусков
    FROM mon_reference WHERE reference_id = p_reference_id
),
cur AS (
    SELECT CASE r.feature
               WHEN 'amount_orig' THEN ln(1 + s.amount_orig)
               WHEN 'rate_orig'   THEN s.rate_orig
               WHEN 'term_months' THEN s.term_months::double precision
           END AS x,
           r.bin_edges, r.n_bins
    FROM portfolio_snapshot s
    JOIN ref r ON s.product = r.product
    WHERE s.report_date = p_date
      AND (r.slice_type = 'portfolio' OR s.is_new)
),
binned AS (
    -- внутренние границы без -inf и +inf; пропуск – последний интервал
    SELECT CASE WHEN x IS NULL THEN n_bins
                ELSE width_bucket(x, bin_edges[2:array_length(bin_edges, 1) - 1]) + 1
           END AS bin
    FROM cur
),
cnt AS (
    SELECT bin, count(*)::double precision AS n FROM binned GROUP BY bin
),
raw AS (
    SELECT g.i AS bin,
           greatest(coalesce(c.n, 0) / (SELECT sum(n) FROM cnt), 0.0001) AS q_raw,
           r.base_shares[g.i] AS p
    FROM ref r
    CROSS JOIN LATERAL generate_series(1, r.n_bins) AS g(i)
    LEFT JOIN cnt c ON c.bin = g.i
),
norm AS (
    SELECT p, q_raw / sum(q_raw) OVER () AS q FROM raw
)
SELECT sum((q - p) * ln(q / p)) FROM norm;
$$;
