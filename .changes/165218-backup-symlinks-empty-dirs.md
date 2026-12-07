# Backup and import preserve symlinks and empty directories

`hermes backup` used to drop every symlink and never wrote a directory member, so a
backup followed by `hermes import` lost file links, directory links and empty folders
while still reporting a complete backup.

The walk now records symlink entries (the link target text as content, `S_IFLNK` in the
zip member's `external_attr`) and directory entries, without ever following a link out of
`HERMES_HOME`. `hermes import` recreates the directories and links with their recorded
targets, writes links last so no member is written through one, refuses absolute targets
or targets that escape the home, and reports an existing non-link path instead of
overwriting it silently.

Refs #165218
