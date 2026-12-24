// A file intake tool is a server tool that saves an attached file to disk and returns its path.
// The UI calls it on attach, it is never offered to the model.
export const FILE_INTAKE_TOOL_SUFFIX = '_put_file';

// same idea for a font file the server needs to draw a document as its author saw it
export const FONT_INTAKE_TOOL_SUFFIX = '_put_font';

// The intake tool names the files it takes with a `pattern` on its `name` parameter (a PDF, say).
// This list is the fallback: binary formats that must never go to the text reader.
export const FILE_INTAKE_EXTENSIONS = ['.docx', '.pptx'];

export const FONT_INTAKE_EXTENSIONS = ['.ttf', '.otf', '.ttc'];

// llama-server refuses a request body over 100 MB, and base64 adds a third
export const FILE_INTAKE_MAX_BYTES = 72 * 1024 * 1024;

// a longer text does not fit in the context, so it is saved for the tools too
export const FILE_INTAKE_MAX_INLINE_TEXT_BYTES = 1024 * 1024;

// the tool answers "saved: <absolute path>", then "needs-fonts: A | B" when the server lacks fonts
export const FILE_INTAKE_SAVED_PREFIX = 'saved: ';
export const FILE_INTAKE_NEEDS_FONTS_PREFIX = 'needs-fonts: ';
export const FILE_INTAKE_FONT_SEPARATOR = ' | ';

// first line of the note the model gets in place of the file content
export const FILE_INTAKE_NOTE_PREFIX = 'This file was saved to disk at: ';

// text the model gets before an attached image that is also saved on disk
export const IMAGE_SAVED_NOTE_PREFIX = 'The next image is also saved on disk at: ';
