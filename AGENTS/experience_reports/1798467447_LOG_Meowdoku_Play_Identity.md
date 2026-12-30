# Meowdoku guest play identity

The public graph's game joins need a portal-issued browser identity. The shared
guest catalogue controls access before the Meowdoku handler runs. The player
profile is a mutable display name and the account session grants separate
permissions. Guest play needs neither a chosen name nor a signed-in account.

## Prompt History

> I think whoever runs the access portal graph needs to be responsible for guest secret management, not letting the client send one, unless..... that's https and a cookie that's safe enough and gives durable identity to guests
