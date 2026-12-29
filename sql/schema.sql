-- Схема базы данных системы мониторинга (рисунок 6 ВКР).
-- PostgreSQL 14+. Срезы секционируются по отчетной дате.

DROP TABLE IF EXISTS mon_cluster_member, mon_cluster_center, mon_signal, mon_metric,
    mon_threshold, mon_reference, portfolio_snapshot, expert_segment CASCADE;

-- Экспертная сегментация: используется только как эталон для сравнения
CREATE TABLE expert_segment (
    segment_code text PRIMARY KEY,
    description  text
);

-- Срезы кредитного портфеля на отчетные даты
CREATE TABLE portfolio_snapshot (
    report_date      date    NOT NULL,
    contract_id      bigint  NOT NULL,
    client_id        bigint,
    product          text    NOT NULL,
    borrower_type    text,
    currency         text,
    rate_type        text,
    issue_date       date,
    term_months      integer,
    amount_orig      double precision,
    rate_orig        double precision,
    balance          double precision,
    rate_current     double precision,
    remaining_term   integer,
    months_on_book   integer,
    is_new           boolean,
    dpd              integer,
    dpd_bucket       text,
    stage            smallint,
    restructured_12m boolean,
    term_bucket      text,
    expert_segment   text REFERENCES expert_segment(segment_code),
    PRIMARY KEY (report_date, contract_id)
) PARTITION BY RANGE (report_date);

-- Базы сравнения: период и границы интервалов PSI.
-- Границы хранятся, чтобы PSI на всех датах считался по одним интервалам.
CREATE TABLE mon_reference (
    reference_id   serial PRIMARY KEY,
    product        text   NOT NULL,
    feature        text   NOT NULL,
    slice_type     text   NOT NULL CHECK (slice_type IN ('portfolio', 'new')),
    period_from    date   NOT NULL,
    period_to      date   NOT NULL,
    bin_edges      double precision[] NOT NULL,
    base_shares    double precision[] NOT NULL,
    n_obs          integer NOT NULL,
    created_at     timestamptz DEFAULT now(),
    method_version text
);

-- Пороги по типу отчетной даты
CREATE TABLE mon_threshold (
    product     text NOT NULL,
    feature     text NOT NULL,
    slice_type  text NOT NULL,
    date_type   text NOT NULL CHECK (date_type IN ('month', 'quarter')),
    warn_level  double precision NOT NULL,
    crit_level  double precision NOT NULL,
    PRIMARY KEY (product, feature, slice_type, date_type)
);

-- Значения метрик на каждую дату
CREATE TABLE mon_metric (
    metric_id      bigserial PRIMARY KEY,
    report_date    date NOT NULL,
    date_type      text NOT NULL,
    product        text NOT NULL,
    feature        text NOT NULL,
    slice_type     text NOT NULL,
    reference_type text NOT NULL CHECK (reference_type IN ('fixed', 'previous')),
    metric         text NOT NULL CHECK (metric IN ('psi', 'ks')),
    value          double precision,
    n_obs          integer
);
CREATE INDEX ON mon_metric (report_date, product);

-- Сигналы
CREATE TABLE mon_signal (
    signal_id   bigserial PRIMARY KEY,
    report_date date NOT NULL,
    product     text NOT NULL,
    feature     text NOT NULL,
    level       text NOT NULL CHECK (level IN ('info', 'warning', 'critical')),
    slice_type  text,
    reference_type text,
    value       double precision,
    status      text DEFAULT 'new',
    comment     text
);

-- Центры кластеров по датам
CREATE TABLE mon_cluster_center (
    report_date  date    NOT NULL,
    product      text    NOT NULL,
    cluster_id   integer NOT NULL,
    center       double precision[] NOT NULL,
    n_contracts  integer,
    is_new_cluster boolean DEFAULT false,
    model_version text,
    PRIMARY KEY (report_date, product, cluster_id)
);

-- Принадлежность договоров к кластерам: для матриц миграции и ARI между датами
CREATE TABLE mon_cluster_member (
    report_date date    NOT NULL,
    product     text    NOT NULL,
    contract_id bigint  NOT NULL,
    cluster_id  integer NOT NULL,
    distance    double precision,
    PRIMARY KEY (report_date, product, contract_id)
);
