-- Q01
SELECT
  event_time,
  trace_id,
  observation_id,
  seq_no,
  type,
  status,
  model,
  tool_name,
  latency_ms
FROM agent_observations
WHERE biz_date BETWEEN DATE '__START_DATE__' AND DATE '__END_DATE__'
  AND tenant = '__TENANT__'
  AND type IN ('GENERATION', 'TOOL')
  AND status IN ('ok', 'error')
ORDER BY event_time DESC, seq_no DESC
LIMIT 50;

-- Q02
SELECT
  trace_id,
  min(event_time) AS started_at,
  count(*) AS observation_count,
  sum(CASE WHEN status <> 'ok' THEN 1 ELSE 0 END) AS failure_count,
  sum(total_cost) AS total_cost,
  sum(latency_ms) AS total_latency_ms
FROM agent_observations
WHERE biz_date BETWEEN DATE '__START_DATE__' AND DATE '__END_DATE__'
GROUP BY trace_id
ORDER BY total_cost DESC, total_latency_ms DESC, trace_id ASC
LIMIT 50;

-- Q03
SELECT
  trace_id,
  seq_no,
  type,
  status,
  model,
  tool_name,
  input,
  output
FROM agent_observations
WHERE trace_id = '__TRACE_ID__'
ORDER BY seq_no ASC;

-- Q04
SELECT
  child.trace_id,
  child.seq_no,
  child.observation_id,
  child.parent_observation_id,
  NULLIF(parent.type, '') AS parent_type,
  child.type AS child_type,
  child.status,
  child.tool_name
FROM agent_observations AS child
LEFT JOIN agent_observations AS parent
  ON child.parent_observation_id = parent.observation_id
WHERE child.trace_id = '__TRACE_ID__'
ORDER BY child.seq_no ASC;

-- Q05
SELECT
  event_time,
  trace_id,
  observation_id,
  tool_name,
  latency_ms,
  2 AS text_score,
  payload
FROM agent_observations
WHERE type = 'TOOL'
  AND status = 'error'
  AND tenant = '__TENANT__'
  AND app = '__APP__'
  AND (input ILIKE '%unable%' OR output ILIKE '%unable%')
  AND (input ILIKE '%open%' OR output ILIKE '%open%')
ORDER BY text_score DESC, latency_ms DESC, event_time DESC
LIMIT 50;

-- Q06
SELECT
  type,
  model,
  count(*) AS observations,
  sum(input_tokens) AS input_tokens,
  sum(output_tokens) AS output_tokens,
  sum(total_cost) AS total_cost,
  avg(latency_ms) AS avg_latency_ms
FROM agent_observations
GROUP BY type, model
ORDER BY total_cost DESC, avg_latency_ms DESC,
  observations DESC, input_tokens DESC, output_tokens DESC,
  type ASC, model ASC
LIMIT 50;

-- Q07
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  payload
FROM agent_observations
WHERE environment = 'prod'
  AND type IN ('GENERATION', 'TOOL', 'RETRIEVAL')
  AND try_variant_get(payload, '$.attr.release_ring', 'VARCHAR') IN ('stable', 'canary')
  AND try_variant_get(payload, '$.attr.retrieval_strategy', 'VARCHAR') IN ('hybrid', 'hybrid_rerank')
  AND try_variant_get(payload, '$.attr.surface', 'VARCHAR') IN ('api', 'workflow_runner')
  AND try_variant_get(payload, '$.attr.prompt_template_version', 'VARCHAR') IN ('pt_2026_03_2', 'pt_2026_04_1', 'pt_2026_04_2')
ORDER BY event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q08
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  input,
  output,
  TRUE AS phrase_match,
  2 AS text_score
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND (input ILIKE '%unable%' OR output ILIKE '%unable%')
  AND (input ILIKE '%open%' OR output ILIKE '%open%')
  AND (input ILIKE '%unable to open%' OR output ILIKE '%unable to open%')
ORDER BY phrase_match DESC, text_score DESC, event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q09
SELECT
  tool_name,
  status,
  count(*) AS observations,
  avg(latency_ms) AS avg_latency_ms
FROM agent_observations
WHERE type = 'TOOL'
GROUP BY tool_name, status
ORDER BY observations DESC, avg_latency_ms DESC, tool_name ASC, status ASC
LIMIT 50;

-- Q10
SELECT
  try_variant_get(payload, '$.provider.stop_reason', 'VARCHAR') AS stop_reason,
  try_variant_get(payload, '$.provider.cache_hit', 'BOOLEAN') AS cache_hit,
  count(*) AS observations,
  avg(latency_ms) AS avg_latency_ms
FROM agent_observations
WHERE type = 'GENERATION'
GROUP BY 1, 2
ORDER BY observations DESC, avg_latency_ms DESC, stop_reason ASC, cache_hit ASC
LIMIT 50;

-- Q11
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  tool_name,
  latency_ms,
  TRUE AS phrase_match,
  2 AS text_score
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND app = '__APP__'
  AND type IN ('GENERATION', 'TOOL', 'RETRIEVAL')
  AND (input ILIKE '%unable%' OR output ILIKE '%unable%')
  AND (input ILIKE '%open%' OR output ILIKE '%open%')
  AND (input ILIKE '%unable to open%' OR output ILIKE '%unable to open%')
ORDER BY phrase_match DESC, text_score DESC, latency_ms DESC, event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q12
SELECT
  try_variant_get(payload, '$.attr.release_ring', 'VARCHAR') AS release_ring,
  try_variant_get(payload, '$.attr.customer_tier', 'VARCHAR') AS customer_tier,
  try_variant_get(payload, '$.attr.retrieval_strategy', 'VARCHAR') AS retrieval_strategy,
  count(*) AS observations,
  avg(latency_ms) AS avg_latency_ms,
  sum(total_cost) AS total_cost
FROM agent_observations
WHERE type IN ('GENERATION', 'TOOL', 'RETRIEVAL')
GROUP BY 1, 2, 3
ORDER BY observations DESC, total_cost DESC,
  release_ring ASC, customer_tier ASC, retrieval_strategy ASC
LIMIT 50;

-- Q13
SELECT
  count(*) AS observations,
  count(DISTINCT trace_id) AS traces,
  max(event_time) AS last_event_time
FROM agent_observations
WHERE biz_date BETWEEN DATE '__START_DATE__' AND DATE '__END_DATE__'
  AND tenant = '__TENANT__'
  AND type IN ('GENERATION', 'TOOL', 'RETRIEVAL', 'EVENT')
  AND (
    input ILIKE '%timeout awaiting headers%'
    OR output ILIKE '%timeout awaiting headers%'
    OR input ILIKE '%retry budget depleted%'
    OR output ILIKE '%retry budget depleted%'
    OR input ILIKE '%transient upstream failure%'
    OR output ILIKE '%transient upstream failure%'
  );

-- Q14
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  tool_name,
  output
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND app = '__APP__'
  AND type IN ('GENERATION', 'TOOL', 'EVENT')
  AND (
    input ILIKE '%deployment%'
    OR output ILIKE '%deployment%'
    OR input ILIKE '%rollback%'
    OR output ILIKE '%rollback%'
    OR output ILIKE '%transient%'
  )
ORDER BY event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q15
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  tool_name,
  latency_ms
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND type IN ('GENERATION', 'TOOL', 'RETRIEVAL', 'EVENT')
  AND (
    input ILIKE '%transient upstream failure%'
    OR output ILIKE '%transient upstream failure%'
    OR input ILIKE '%retry budget depleted%'
    OR output ILIKE '%retry budget depleted%'
    OR input ILIKE '%connector timeout%'
    OR output ILIKE '%connector timeout%'
  )
ORDER BY latency_ms DESC, event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q16
SELECT
  event_time,
  trace_id,
  observation_id,
  type,
  status,
  try_variant_get(payload, '$.attr.release_ring', 'VARCHAR') AS release_ring,
  try_variant_get(payload, '$.attr.customer_tier', 'VARCHAR') AS customer_tier,
  try_variant_get(payload, '$.attr.traffic_cluster', 'VARCHAR') AS traffic_cluster
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND environment = 'prod'
  AND type IN ('GENERATION', 'TOOL', 'RETRIEVAL')
  AND try_variant_get(payload, '$.attr.release_ring', 'VARCHAR') = '__RELEASE_RING__'
  AND try_variant_get(payload, '$.attr.customer_tier', 'VARCHAR') = '__CUSTOMER_TIER__'
  AND try_variant_get(payload, '$.attr.traffic_cluster', 'VARCHAR') = '__TRAFFIC_CLUSTER__'
ORDER BY event_time DESC, trace_id DESC, observation_id DESC
LIMIT 50;

-- Q17
SELECT
  trace_id,
  observation_id,
  seq_no,
  type,
  status,
  try_variant_get(payload, '$.attr.request_key', 'VARCHAR') AS request_key,
  try_variant_get(payload, '$.attr.workflow_variant', 'VARCHAR') AS workflow_variant
FROM agent_observations
WHERE tenant = '__TENANT__'
  AND try_variant_get(payload, '$.attr.request_key', 'VARCHAR') = '__REQUEST_KEY__'
  AND try_variant_get(payload, '$.attr.workflow_variant', 'VARCHAR') = '__WORKFLOW_VARIANT__'
ORDER BY seq_no ASC, observation_id ASC
LIMIT 100;

-- Q18
SELECT
  try_variant_get(payload, '$.attr.prompt_template_version', 'VARCHAR') AS prompt_template_version,
  count(*) AS observations,
  count(DISTINCT trace_id) AS traces,
  avg(latency_ms) AS avg_latency_ms,
  sum(total_cost) AS total_cost
FROM agent_observations
WHERE type IN ('GENERATION', 'REASONING', 'TOOL')
GROUP BY 1
ORDER BY observations DESC, total_cost DESC, prompt_template_version ASC
LIMIT 20;

-- Q19
SELECT
  try_variant_get(payload, '$.attr.deployment_channel', 'VARCHAR') AS deployment_channel,
  try_variant_get(payload, '$.attr.release_ring', 'VARCHAR') AS release_ring,
  count(*) AS incident_observations,
  count(DISTINCT trace_id) AS incident_traces,
  avg(latency_ms) AS avg_latency_ms
FROM agent_observations
WHERE type IN ('GENERATION', 'TOOL', 'RETRIEVAL', 'EVENT')
  AND (
    input ILIKE '%error%'
    OR output ILIKE '%error%'
    OR input ILIKE '%timeout%'
    OR output ILIKE '%timeout%'
    OR input ILIKE '%retry%'
    OR output ILIKE '%retry%'
  )
GROUP BY 1, 2
ORDER BY incident_observations DESC, incident_traces DESC, deployment_channel ASC, release_ring ASC
LIMIT 20;

-- Q20
SELECT
  try_variant_get(payload, '$.attr.workflow_variant', 'VARCHAR') AS workflow_variant,
  try_variant_get(payload, '$.attr.policy_pack', 'VARCHAR') AS policy_pack,
  count(*) AS observations,
  count(DISTINCT tenant) AS tenants,
  avg(latency_ms) AS avg_latency_ms,
  sum(total_cost) AS total_cost
FROM agent_observations
WHERE type IN ('GENERATION', 'TOOL', 'RETRIEVAL', 'REASONING')
GROUP BY 1, 2
ORDER BY observations DESC, total_cost DESC, workflow_variant ASC, policy_pack ASC
LIMIT 20;
