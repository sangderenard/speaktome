# Authentication service rename

See the [audit](../1798470839_AUDIT_Authentication_Service_Rename.md) for the pinned inventory, migration risks, and effort.

1. Confirm the replacement name and whether the release target is public branding, removal from active contracts, or a separately approved history purge.
2. Map the old names to the existing identity service and to distinct game or product labels. Coordinate with the in-progress Turing service and Nodus graph edits.
3. Change maintained sources and generators, publish replacement builds, and test authentication, guest identity, OAuth clients, registered graph isolation, and native link samples through their normal entry points.
4. Rehearse deployment and rollback on restored state. Cut over the affected consumers, verify effective production configuration, and retire legacy identifiers within the agreed scope.
