# Recheck guest connector and resident foyer

SpeakToMe ticket `4ca9a8022394490cbb0c7ff1d672e706` remains investigating. The trial guest connector currently fails at its external MCP SSE tunnel with HTTP 429 before SpeakToMe can answer. Once transport works, check supported guest verbs and read-only catalog permissions. The operator's `foyer_status` independently returns 503 because no resident host is attached. Arrange an existing browser host to register and poll through `livingDataStaticHost.reside()` before expecting the foyer to serve a guest.
