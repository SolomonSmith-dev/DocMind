# Harbor Ridge: roles

Harbor Ridge is a simulated customer. These users are made up.

## Groups and users

| Group | User | Job |
| --- | --- | --- |
| `managers` | `maya.chen` | Property manager |
| `leasing` | `devon.brooks` | Leasing agent |
| `maintenance` | `carlos.vega` | Maintenance lead |

The identity provider (Keycloak) puts the group names in the `groups` claim of each token. DocMind reads the claim. It keeps no user list of its own in field mode.

## What each group may read

| Folder | managers | leasing | maintenance |
| --- | --- | --- | --- |
| `executive/` | yes | no | no |
| `finance/` | yes | no | no |
| `vendors/` | yes | no | no |
| `leases/` | yes | yes | no |
| `maintenance/` | yes | no | yes |
| `policies/` | yes | yes | yes |

The source of truth is `../access-rules.yaml`. This table is a copy for readers.

## Rules

1. **Default deny.** A file in a folder with no rule is not ingested. Ingest stops with an error.
2. **A user in several groups** may read what any of their groups may read. The role shown on screen is the highest one, in this order: `managers`, then `leasing`, then `maintenance`.
3. **A token with no known group is rejected** with HTTP 403. An empty group list never reaches the search.
4. **The same file in two folders** with different rules keeps only the groups that both rules allow. If no group is in both, the file is not ingested and the ingest report says why.
5. **A denied question gets the same reply as a question with no answer:** "I could not find an answer in the documents you have access to." The reply has no citations, so nobody can test whether a hidden file exists.
