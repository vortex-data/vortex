-- SPDX-License-Identifier: Apache-2.0
-- SPDX-FileCopyrightText: Copyright the Vortex contributors

-- single-groupby-1-1-1
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user
FROM cpu
WHERE hostname = 'host_249'
  AND "time" >= TIMESTAMP '2016-01-03 12:26:46.646325'
  AND "time" < TIMESTAMP '2016-01-03 13:26:46.646325'
GROUP BY minute
ORDER BY minute ASC;

-- single-groupby-1-1-12
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user
FROM cpu
WHERE hostname = 'host_249'
  AND "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325'
GROUP BY minute
ORDER BY minute ASC;

-- single-groupby-1-8-1
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user
FROM cpu
WHERE hostname IN ('host_249', 'host_1403', 'host_1435', 'host_3539',
                   'host_3639', 'host_3075', 'host_815', 'host_2121')
  AND "time" >= TIMESTAMP '2016-01-03 12:26:46.646325'
  AND "time" < TIMESTAMP '2016-01-03 13:26:46.646325'
GROUP BY minute
ORDER BY minute ASC;

-- single-groupby-5-1-1
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user,
       max(usage_system) AS max_usage_system,
       max(usage_idle) AS max_usage_idle,
       max(usage_nice) AS max_usage_nice,
       max(usage_iowait) AS max_usage_iowait
FROM cpu
WHERE hostname = 'host_249'
  AND "time" >= TIMESTAMP '2016-01-03 12:26:46.646325'
  AND "time" < TIMESTAMP '2016-01-03 13:26:46.646325'
GROUP BY minute
ORDER BY minute ASC;

-- single-groupby-5-1-12
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user,
       max(usage_system) AS max_usage_system,
       max(usage_idle) AS max_usage_idle,
       max(usage_nice) AS max_usage_nice,
       max(usage_iowait) AS max_usage_iowait
FROM cpu
WHERE hostname = 'host_249'
  AND "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325'
GROUP BY minute
ORDER BY minute ASC;

-- single-groupby-5-8-1
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user) AS max_usage_user,
       max(usage_system) AS max_usage_system,
       max(usage_idle) AS max_usage_idle,
       max(usage_nice) AS max_usage_nice,
       max(usage_iowait) AS max_usage_iowait
FROM cpu
WHERE hostname IN ('host_249', 'host_1403', 'host_1435', 'host_3539',
                   'host_3639', 'host_3075', 'host_815', 'host_2121')
  AND "time" >= TIMESTAMP '2016-01-03 12:26:46.646325'
  AND "time" < TIMESTAMP '2016-01-03 13:26:46.646325'
GROUP BY minute
ORDER BY minute ASC;

-- cpu-max-all-1
SELECT date_trunc('hour', "time") AS hour,
       max(usage_user) AS max_usage_user,
       max(usage_system) AS max_usage_system,
       max(usage_idle) AS max_usage_idle,
       max(usage_nice) AS max_usage_nice,
       max(usage_iowait) AS max_usage_iowait,
       max(usage_irq) AS max_usage_irq,
       max(usage_softirq) AS max_usage_softirq,
       max(usage_steal) AS max_usage_steal,
       max(usage_guest) AS max_usage_guest,
       max(usage_guest_nice) AS max_usage_guest_nice
FROM cpu
WHERE hostname = 'host_249'
  AND "time" >= TIMESTAMP '2016-01-01 11:48:31.646325'
  AND "time" < TIMESTAMP '2016-01-01 19:48:31.646325'
GROUP BY hour
ORDER BY hour;

-- cpu-max-all-8
SELECT date_trunc('hour', "time") AS hour,
       max(usage_user) AS max_usage_user,
       max(usage_system) AS max_usage_system,
       max(usage_idle) AS max_usage_idle,
       max(usage_nice) AS max_usage_nice,
       max(usage_iowait) AS max_usage_iowait,
       max(usage_irq) AS max_usage_irq,
       max(usage_softirq) AS max_usage_softirq,
       max(usage_steal) AS max_usage_steal,
       max(usage_guest) AS max_usage_guest,
       max(usage_guest_nice) AS max_usage_guest_nice
FROM cpu
WHERE hostname IN ('host_249', 'host_1403', 'host_1435', 'host_3539',
                   'host_3639', 'host_3075', 'host_815', 'host_2121')
  AND "time" >= TIMESTAMP '2016-01-01 11:48:31.646325'
  AND "time" < TIMESTAMP '2016-01-01 19:48:31.646325'
GROUP BY hour
ORDER BY hour;

-- double-groupby-1
SELECT date_trunc('hour', "time") AS hour, hostname,
       avg(usage_user) AS mean_usage_user
FROM cpu
WHERE "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325'
GROUP BY 1, 2
ORDER BY hour, hostname;

-- double-groupby-5
SELECT date_trunc('hour', "time") AS hour, hostname,
       avg(usage_user) AS mean_usage_user,
       avg(usage_system) AS mean_usage_system,
       avg(usage_idle) AS mean_usage_idle,
       avg(usage_nice) AS mean_usage_nice,
       avg(usage_iowait) AS mean_usage_iowait
FROM cpu
WHERE "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325'
GROUP BY 1, 2
ORDER BY hour, hostname;

-- double-groupby-all
SELECT date_trunc('hour', "time") AS hour, hostname,
       avg(usage_user) AS mean_usage_user,
       avg(usage_system) AS mean_usage_system,
       avg(usage_idle) AS mean_usage_idle,
       avg(usage_nice) AS mean_usage_nice,
       avg(usage_iowait) AS mean_usage_iowait,
       avg(usage_irq) AS mean_usage_irq,
       avg(usage_softirq) AS mean_usage_softirq,
       avg(usage_steal) AS mean_usage_steal,
       avg(usage_guest) AS mean_usage_guest,
       avg(usage_guest_nice) AS mean_usage_guest_nice
FROM cpu
WHERE "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325'
GROUP BY 1, 2
ORDER BY hour, hostname;

-- high-cpu-all
SELECT *
FROM cpu
WHERE usage_user > 90.0
  AND "time" >= TIMESTAMP '2016-01-02 11:22:40.646325'
  AND "time" < TIMESTAMP '2016-01-02 23:22:40.646325';

-- high-cpu-1
SELECT *
FROM cpu
WHERE usage_user > 90.0
  AND "time" >= TIMESTAMP '2016-01-02 23:35:31.138978'
  AND "time" < TIMESTAMP '2016-01-03 11:35:31.138978'
  AND hostname = 'host_1035';

-- lastpoint
WITH latest AS (
    SELECT hostname, max("time") AS last_time
    FROM cpu
    GROUP BY hostname
)
SELECT cpu.*
FROM cpu JOIN latest ON cpu.hostname = latest.hostname
    AND cpu."time" = latest.last_time
ORDER BY cpu.hostname;

-- groupby-orderby-limit
SELECT date_trunc('minute', "time") AS minute,
       max(usage_user)
FROM cpu
WHERE "time" < TIMESTAMP '2016-01-03 13:26:46.646325'
GROUP BY minute
ORDER BY minute DESC
LIMIT 5;
