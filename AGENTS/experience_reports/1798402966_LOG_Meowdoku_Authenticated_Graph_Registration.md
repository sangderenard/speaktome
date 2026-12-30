# Meowdoku authenticated graph registration

The signed-in graph feed now supports independently registered instances over HTTPS. An account session can register a generated instance ID and a display label, then publish to that ID's feed. Each registration has its own snapshot, rate limit, and lifetime. Browsers can select the account's active instances from the existing graph page. A second account cannot read or update those registrations.

The Go To test launcher can use this publication route with an authorized Meowdoku session file. The publisher registers before the test creates its graph. The normal test scheduler then runs the graph page, and the order test waits for Meowdoku to accept the first reading. The existing static native mesh route remains available separately. The captured running House snapshot passed the topology projection, including its empty nested canvases.

The endpoint and launcher were changed in source. The live Meowdoku service and full Go To instance were not restarted or launched in this turn.

## Prompt History

> with authentication, the server should be changed to allow arbitrary registration
