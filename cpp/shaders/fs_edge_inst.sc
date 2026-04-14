$input v_instanceData

#include <bgfx_shader.sh>

uniform vec4 u_edgeColor;

void main()
{
	float flags = v_instanceData.w;
	float isGhost = step(2.5, flags);

	float alpha = u_edgeColor.a * (1.0 - isGhost);
	gl_FragColor = vec4(u_edgeColor.rgb, alpha);
}
