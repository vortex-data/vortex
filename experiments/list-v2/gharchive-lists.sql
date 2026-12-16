-- List queries over one day of GitHub Archive (2024-10-01, 5.18M events), for the list
-- layout experiments. Run with VORTEX_BENCH_GHARCHIVE_SQL pointing at this file. The harness
-- splits the file on semicolons, so a comment must never contain one.
--
-- payload.commits is a list of structs on push events (3.07M of the rows, 4.4M commits, at
-- most 20 a push) and null elsewhere. payload.pull_request.labels and payload.issue.labels
-- are lists of structs three structs deep, present on about a tenth of the rows.

-- L0. Every list of commits.
select payload.commits from events;

-- L1. Lengths only.
select sum(array_length(payload.commits)) from events;

-- L2. One leaf of every element.
select sum(length(message)) from (select unnest(payload.commits)['message'] as message from events);

-- L3. A leaf of a struct inside every element.
select count(distinct email) from (select unnest(payload.commits)['author']['email'] as email from events);

-- L4. The lists of the rows a selective filter on another column keeps (0.24% of the rows).
select payload.commits from events where repo.name like 'microsoft/%';

-- L5. The lists of one event type, a list three structs deep.
select payload.pull_request.labels from events where type = 'PullRequestEvent';

-- L6. One row by key.
select payload.commits from events where id = '42435194902';

-- L7. Two sibling lists of the rows a bot wrote (1.6% of the rows).
select payload.commits, payload.pull_request.labels from events where actor.login = 'renovate[bot]';

-- L8. The first rows.
select payload.commits from events limit 10;

-- L9. Null lists counted.
select count(*) from events where payload.issue.labels is null;
