# House player origin

On December 29, the direct HTTPS host returned `Same-origin HTTPS required` from the registered House route. The shared gateway replaced the browser-facing Host with the address of the House gateway's loopback socket. The gateway serving True Blank did not have that extra hop. The canonical public origin also passed because it matched the House portal's configured account origin.

In the running gateway's `site-narrator-publish/nodus` checkout, the instance router now passes the public authority and origin headers through HTTP and WebSocket forwarding. The local registry still selects the backend socket. The regression test covers the direct HTTPS origin, the named front proxy, and the existing origin rejection. The transport suite passed all 26 tests.

At `https://home.speaktome.dev/marble-studio/graph`, a guest chose House and Text adventure, received the Rear Path description from `look`, and released the seat. This used the deployed gateway before the patch. The command runner rejected the gateway reload, and the original process still held port 8767. The patch remains in the live source checkout and needs a gateway reload before the direct host can be retested.

## Prompt History

> in getting this error trying to join house, which is missing its text adventure interface
>
> Same-origin HTTPS required
