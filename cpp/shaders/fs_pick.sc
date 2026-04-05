$input v_color0

#include <bgfx_shader.sh>

uniform vec4 u_idColor;

void main()
{
	gl_FragColor = u_idColor;
}
